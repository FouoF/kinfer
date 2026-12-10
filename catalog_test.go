package main

import (
	"strings"
	"testing"
)

func TestCatalogCardRendersMarkdownWithoutEmbeddedHTML(t *testing.T) {
	markdown := []byte("---\r\nlicense: apache-2.0\r\n---\r\n\r\n" +
		"# Model overview\n\n[Usage](docs/usage.md)\n\n![Diagram](images/diagram.png)\n\n" +
		"<iframe src=\"https://example.com/\"></iframe>\n")
	var detail catalogDetail
	if err := detail.setCard(markdown, "https://huggingface.co/example/model/resolve/main/"); err != nil {
		t.Fatal(err)
	}
	if detail.CardStatus != "available" {
		t.Fatalf("card status = %q", detail.CardStatus)
	}
	for _, expected := range []string{
		`<h1 id="model-overview">Model overview</h1>`,
		`href="https://huggingface.co/example/model/resolve/main/docs/usage.md"`,
		`src="https://huggingface.co/example/model/resolve/main/images/diagram.png"`,
	} {
		if !strings.Contains(detail.CardHTML, expected) {
			t.Errorf("rendered card is missing %q", expected)
		}
	}
	for _, omitted := range []string{"<iframe", "license: apache-2.0"} {
		if strings.Contains(detail.CardHTML, omitted) {
			t.Errorf("rendered card contains %q", omitted)
		}
	}
}
