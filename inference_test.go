package main

import "testing"
import "time"

func TestProbeDue(t *testing.T) {
	now := time.Now()
	if !probeDue(nil, now) {
		t.Fatal("a generation without a probe should be checked")
	}
	if probeDue(&inferenceCheck{Success: true, Time: now}, now.Add(time.Hour)) {
		t.Fatal("a successful probe should not be repeated")
	}
	failed := &inferenceCheck{Success: false, Time: now}
	if probeDue(failed, now.Add(29*time.Second)) {
		t.Fatal("a failed probe should wait before retrying")
	}
	if !probeDue(failed, now.Add(30*time.Second)) {
		t.Fatal("a failed probe should retry after the wait")
	}
}
