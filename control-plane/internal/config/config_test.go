package config

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"go.yaml.in/yaml/v3"
)

const example = "../../config.example.yaml"

func env(t *testing.T, keys string) {
	t.Setenv("RELAY_DATABASE_URL", "postgres://x")
	t.Setenv("RELAY_WORKER_TOKEN", "w")
	t.Setenv("RELAY_API_KEYS", keys)
}

// Decoding into a zero value also proves the example leaves nothing out.
func TestExampleIsTheDefault(t *testing.T) {
	b, err := os.ReadFile(example)
	if err != nil {
		t.Fatal(err)
	}
	var got Config
	d := yaml.NewDecoder(bytes.NewReader(b))
	d.KnownFields(true)
	if err := d.Decode(&got); err != nil {
		t.Fatal(err)
	}
	want := Default()
	if len(got.Clients) != 0 {
		t.Fatal("example must not override clients")
	}
	got.Clients = nil
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v\nwant %+v", got, want)
	}
	env(t, "a:k")
	if _, err := Load(example); err != nil {
		t.Fatal(err)
	}
}

func TestLoad(t *testing.T) {
	cases := []struct{ name, yaml, keys, wantErr string }{
		{"defaults", "", "a:k, b:k2", ""},
		{"override", "clients:\n  a:\n    burst: 7\n", "a:k", ""},
		{"unknown field", "nope: 1\n", "a:k", "nope"},
		{"bad policy", "scheduler:\n  policy: random\n", "a:k", "scheduler.policy"},
		{"negative token cap", "batching:\n  max_batch_tokens: -1\n", "a:k", "max_batch_tokens"},
		{"bad keys", "", "justakey", "RELAY_API_KEYS"},
		{"no keys", "", "", "RELAY_API_KEYS is required"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			env(t, c.keys)
			path := filepath.Join(t.TempDir(), "c.yaml")
			if c.yaml == "" {
				path = ""
			} else if err := os.WriteFile(path, []byte(c.yaml), 0o600); err != nil {
				t.Fatal(err)
			}
			cfg, err := Load(path)
			if c.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), c.wantErr) {
					t.Fatalf("error %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if c.name == "override" && (cfg.QuotaFor("a").Burst != 7 || cfg.QuotaFor("z") != cfg.Limits.Default) {
				t.Fatal("quota override")
			}
		})
	}
}
