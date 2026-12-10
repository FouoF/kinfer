package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestFixedSessionTokenIdentifiesTheConsoleUser(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/api/v1/keys", nil)
	req.Header.Set("Authorization", "Bearer "+sessionToken)
	user, err := (&server{}).principal(req)
	if err != nil || user != sessionUser {
		t.Fatalf("user %q err %v", user, err)
	}
}

func TestMissingSessionTokenIsRejected(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/api/v1/keys", nil)
	_, err := (&server{}).principal(req)
	api, ok := err.(*apiError)
	if !ok || api.Status != 401 || api.Code != "USER_TOKEN_REQUIRED" {
		t.Fatalf("got %v", err)
	}
}
