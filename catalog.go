package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/extension"
	"github.com/yuin/goldmark/parser"
	"github.com/yuin/goldmark/text"
)

const (
	hfOrigin         = "https://huggingface.co"
	msOrigin         = "https://modelscope.cn"
	catalogPageSize  = 24
	msCatalogMaxPage = 3000 / catalogPageSize
	catalogBodyLimit = 2 << 20
)

var (
	catalogHTTP = &http.Client{
		Timeout: 10 * time.Second,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 4 || req.URL.Scheme != "https" || req.URL.Host != via[0].URL.Host {
				return http.ErrUseLastResponse
			}
			return nil
		},
	}
	catalogRepo  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$`)
	catalogTask  = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,79}$`)
	nextHFLink   = regexp.MustCompile(`<([^<>]+)>;\s*rel="next"`)
	gitHash      = regexp.MustCompile(`^[a-f0-9]{40}$`)
	cardMarkdown = goldmark.New(
		goldmark.WithExtensions(extension.GFM),
		goldmark.WithParserOptions(parser.WithAutoHeadingID()),
	)
)

type catalogModel struct {
	ID          string   `json:"id"`
	Name        string   `json:"name,omitempty"`
	Description string   `json:"description,omitempty"`
	Tasks       []string `json:"tasks,omitempty"`
	License     string   `json:"license,omitempty"`
	UpdatedAt   string   `json:"updatedAt,omitempty"`
	Downloads   *int64   `json:"downloads,omitempty"`
	Likes       *int64   `json:"likes,omitempty"`
	Gated       bool     `json:"gated"`
}

type catalogPage struct {
	Items      []catalogModel `json:"items"`
	NextCursor string         `json:"nextCursor,omitempty"`
}

type catalogDetail struct {
	catalogModel
	SourceURL  string `json:"sourceUrl"`
	Revision   string `json:"revision,omitempty"`
	Deployable bool   `json:"deployable"`
	CardStatus string `json:"cardStatus"`
	CardHTML   string `json:"cardHtml,omitempty"`
}

type hfModel struct {
	ID          string          `json:"id"`
	Task        string          `json:"pipeline_tag"`
	Tags        []string        `json:"tags"`
	Downloads   *int64          `json:"downloads"`
	Likes       *int64          `json:"likes"`
	LastChanged string          `json:"lastModified"`
	SHA         string          `json:"sha"`
	Gated       json.RawMessage `json:"gated"`
	Private     bool            `json:"private"`
	Disabled    bool            `json:"disabled"`
}

func (m hfModel) summary() catalogModel {
	item := catalogModel{ID: m.ID, Downloads: m.Downloads, Likes: m.Likes, UpdatedAt: m.LastChanged,
		Gated: string(m.Gated) == "true" || string(m.Gated) == `"auto"` || string(m.Gated) == `"manual"`}
	if m.Task != "" {
		item.Tasks = []string{m.Task}
	}
	for _, tag := range m.Tags {
		if license, ok := strings.CutPrefix(tag, "license:"); ok {
			item.License = license
			break
		}
	}
	return item
}

type msModel struct {
	ID          string   `json:"id"`
	Name        string   `json:"display_name"`
	Description string   `json:"description"`
	Tasks       []string `json:"tasks"`
	License     string   `json:"license"`
	UpdatedAt   string   `json:"last_modified"`
	Downloads   *int64   `json:"downloads"`
	Likes       *int64   `json:"likes"`
	Gated       bool     `json:"gated"`
	Private     bool     `json:"private"`
	Readme      string   `json:"readme"`
}

func (m msModel) summary() catalogModel {
	return catalogModel{ID: m.ID, Name: m.Name, Description: m.Description, Tasks: m.Tasks, License: m.License,
		UpdatedAt: m.UpdatedAt, Downloads: m.Downloads, Likes: m.Likes, Gated: m.Gated}
}

type msResponse[T any] struct {
	Success bool `json:"success"`
	Data    T    `json:"data"`
}

func catalogUnavailable(provider string) error {
	return problem(502, "CATALOG_UPSTREAM", provider+" returned an invalid or unavailable catalog response")
}

func fetchCatalog(ctx context.Context, provider, endpoint string) ([]byte, http.Header, int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, nil, 0, err
	}
	resp, err := catalogHTTP.Do(req)
	if err != nil {
		return nil, nil, 0, catalogUnavailable(provider)
	}
	defer resp.Body.Close()
	if resp.StatusCode == 429 {
		return nil, nil, 0, problem(503, "CATALOG_RATE_LIMIT", provider+" is rate limiting requests")
	}
	if resp.StatusCode != http.StatusOK {
		return nil, resp.Header, resp.StatusCode, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, catalogBodyLimit+1))
	if err != nil || len(body) > catalogBodyLimit {
		return nil, nil, 0, catalogUnavailable(provider)
	}
	return body, resp.Header, resp.StatusCode, nil
}

func catalogJSON[T any](ctx context.Context, provider, endpoint string, target *T) (http.Header, error) {
	data, headers, status, err := fetchCatalog(ctx, provider, endpoint)
	if err != nil {
		return nil, err
	}
	switch status {
	case http.StatusUnauthorized, http.StatusForbidden, http.StatusNotFound:
		return nil, problem(404, "CATALOG_REPO_NOT_FOUND", "repository not found or not public")
	case http.StatusOK:
		if err := json.Unmarshal(data, target); err == nil {
			return headers, nil
		}
	}
	return nil, catalogUnavailable(provider)
}

func listCatalog(w http.ResponseWriter, r *http.Request) error {
	query := r.URL.Query()
	provider := r.PathValue("provider")
	search := strings.TrimSpace(query.Get("q"))
	task := query.Get("task")
	sort := query.Get("sort")
	cursor := query.Get("cursor")
	if len(search) > 240 || (task != "" && !catalogTask.MatchString(task)) || len(cursor) > 2048 ||
		(sort != "" && sort != "downloads" && sort != "updated") {
		return problem(400, "INVALID_CATALOG_QUERY", "invalid catalog search, task, sort or cursor")
	}
	params := url.Values{}
	if search != "" {
		params.Set("search", search)
	}
	if sort == "downloads" {
		params.Set("sort", "downloads")
	}
	var page catalogPage
	var err error
	switch provider {
	case "hf":
		if sort != "downloads" {
			params.Set("sort", "lastModified")
			if sort == "" {
				params.Set("sort", "trendingScore")
			}
		}
		if task != "" {
			params.Set("pipeline_tag", task)
		}
		params["expand"] = []string{"pipeline_tag", "tags", "downloads", "likes", "lastModified", "private", "gated", "disabled"}
		params.Set("limit", strconv.Itoa(catalogPageSize))
		if cursor != "" {
			params.Set("cursor", cursor)
		}
		page, err = listHF(r.Context(), params)
	case "modelscope":
		if sort == "updated" {
			params.Set("sort", "last_modified")
		}
		if task != "" {
			params.Set("filter.task", task)
		}
		number := 1
		if cursor != "" {
			number, err = strconv.Atoi(cursor)
			if err != nil || number < 1 || number > msCatalogMaxPage {
				return problem(400, "INVALID_CATALOG_CURSOR", "invalid ModelScope page cursor")
			}
		}
		params.Set("page_size", strconv.Itoa(catalogPageSize))
		params.Set("page_number", strconv.Itoa(number))
		page, err = listMS(r.Context(), params, number)
	default:
		return problem(400, "INVALID_CATALOG_PROVIDER", "choose hf or modelscope")
	}
	if err != nil {
		return err
	}
	jsonReply(w, 200, page)
	return nil
}

func listHF(ctx context.Context, params url.Values) (catalogPage, error) {
	var models []hfModel
	headers, err := catalogJSON(ctx, "Hugging Face", hfOrigin+"/api/models?"+params.Encode(), &models)
	if err != nil {
		return catalogPage{}, err
	}
	page := catalogPage{Items: make([]catalogModel, 0, len(models))}
	for _, model := range models {
		if !model.Private && !model.Disabled && catalogRepo.MatchString(model.ID) {
			page.Items = append(page.Items, model.summary())
		}
	}
	if next := nextHFLink.FindStringSubmatch(strings.Join(headers.Values("Link"), ",")); len(next) > 0 {
		link, err := url.Parse(next[1])
		if err != nil || link.Query().Get("cursor") == "" {
			return catalogPage{}, catalogUnavailable("Hugging Face")
		}
		page.NextCursor = link.Query().Get("cursor")
	}
	return page, nil
}

func listMS(ctx context.Context, params url.Values, number int) (catalogPage, error) {
	var result msResponse[struct {
		Models []msModel `json:"models"`
		Total  int       `json:"total_count"`
	}]
	if _, err := catalogJSON(ctx, "ModelScope", msOrigin+"/openapi/v1/models?"+params.Encode(), &result); err != nil {
		return catalogPage{}, err
	}
	if !result.Success {
		return catalogPage{}, catalogUnavailable("ModelScope")
	}
	items := make([]catalogModel, 0, len(result.Data.Models))
	for _, model := range result.Data.Models {
		if !model.Private && modelRepoPattern.MatchString(model.ID) {
			items = append(items, model.summary())
		}
	}
	page := catalogPage{Items: items}
	if number < msCatalogMaxPage && number*catalogPageSize < result.Data.Total {
		page.NextCursor = strconv.Itoa(number + 1)
	}
	return page, nil
}

func getCatalogModel(w http.ResponseWriter, r *http.Request) error {
	repo := r.URL.Query().Get("repo")
	provider := r.PathValue("provider")
	if !catalogRepo.MatchString(repo) || strings.Contains(repo, "..") || (provider == "modelscope" && !modelRepoPattern.MatchString(repo)) {
		return problem(400, "INVALID_CATALOG_REPO", "invalid model repository")
	}
	var detail catalogDetail
	var err error
	switch provider {
	case "hf":
		detail, err = getHFModel(r.Context(), repo)
	case "modelscope":
		detail, err = getMSModel(r.Context(), repo)
	default:
		return problem(400, "INVALID_CATALOG_PROVIDER", "choose hf or modelscope")
	}
	if err != nil {
		return err
	}
	jsonReply(w, 200, detail)
	return nil
}

func getHFModel(ctx context.Context, repo string) (catalogDetail, error) {
	var model hfModel
	if _, err := catalogJSON(ctx, "Hugging Face", hfOrigin+"/api/models/"+repo, &model); err != nil {
		return catalogDetail{}, err
	}
	if model.Private || model.Disabled {
		return catalogDetail{}, problem(404, "CATALOG_REPO_NOT_FOUND", "repository not found or not public")
	}
	if !catalogRepo.MatchString(model.ID) || (model.SHA != "" && !gitHash.MatchString(model.SHA)) {
		return catalogDetail{}, catalogUnavailable("Hugging Face")
	}
	item := model.summary()
	detail := catalogDetail{catalogModel: item, SourceURL: hfOrigin + "/" + model.ID, Revision: model.SHA}
	if detail.Revision == "" {
		detail.CardStatus = "missing"
		return detail, nil
	}
	detail.Deployable = !item.Gated && modelRepoPattern.MatchString(model.ID)
	rawOrigin := detail.SourceURL + "/resolve/" + detail.Revision + "/"
	markdown, _, status, err := fetchCatalog(ctx, "Hugging Face", rawOrigin+"README.md")
	if err != nil {
		return catalogDetail{}, err
	}
	switch status {
	case http.StatusNotFound:
		detail.CardStatus = "missing"
	case http.StatusUnauthorized, http.StatusForbidden:
		detail.CardStatus = "restricted"
	case http.StatusOK:
		err = detail.setCard(markdown, rawOrigin)
	default:
		return catalogDetail{}, catalogUnavailable("Hugging Face")
	}
	return detail, err
}

func getMSModel(ctx context.Context, repo string) (catalogDetail, error) {
	var model msResponse[msModel]
	if _, err := catalogJSON(ctx, "ModelScope", msOrigin+"/openapi/v1/models/"+repo, &model); err != nil {
		return catalogDetail{}, err
	}
	if !model.Success || !modelRepoPattern.MatchString(model.Data.ID) {
		return catalogDetail{}, catalogUnavailable("ModelScope")
	}
	if model.Data.Private {
		return catalogDetail{}, problem(404, "CATALOG_REPO_NOT_FOUND", "repository not found or not public")
	}
	detail := catalogDetail{catalogModel: model.Data.summary(), SourceURL: msOrigin + "/models/" + model.Data.ID,
		Revision: "master", Deployable: !model.Data.Gated}
	err := detail.setCard([]byte(model.Data.Readme), detail.SourceURL+"/resolve/master/")
	return detail, err
}

func (d *catalogDetail) setCard(markdown []byte, origin string) error {
	markdown = bytes.TrimPrefix(markdown, []byte{0xef, 0xbb, 0xbf})
	markdown = bytes.ReplaceAll(markdown, []byte("\r\n"), []byte("\n"))
	if rest, ok := bytes.CutPrefix(markdown, []byte("---\n")); ok {
		if _, body, found := bytes.Cut(rest, []byte("\n---\n")); found {
			markdown = body
		}
	}
	if len(bytes.TrimSpace(markdown)) == 0 {
		d.CardStatus = "missing"
		return nil
	}
	base, err := url.Parse(origin)
	if err != nil {
		return err
	}
	document := cardMarkdown.Parser().Parse(text.NewReader(markdown))
	err = ast.Walk(document, func(node ast.Node, entering bool) (ast.WalkStatus, error) {
		if !entering {
			return ast.WalkContinue, nil
		}
		switch element := node.(type) {
		case *ast.Link:
			element.Destination = cardLink(base, element.Destination, false)
		case *ast.Image:
			element.Destination = cardLink(base, element.Destination, true)
		}
		return ast.WalkContinue, nil
	})
	if err != nil {
		return err
	}
	var html bytes.Buffer
	if err := cardMarkdown.Renderer().Render(&html, markdown, document); err != nil {
		return fmt.Errorf("render model card: %w", err)
	}
	d.CardStatus = "available"
	d.CardHTML = html.String()
	return nil
}

func cardLink(base *url.URL, destination []byte, image bool) []byte {
	u, err := url.Parse(string(destination))
	if err != nil || u.User != nil {
		return nil
	}
	if !image && len(destination) != 0 && destination[0] == '#' {
		return destination
	}
	u = base.ResolveReference(u)
	if u.Scheme != "https" && (image || u.Scheme != "http") {
		return nil
	}
	return []byte(u.String())
}
