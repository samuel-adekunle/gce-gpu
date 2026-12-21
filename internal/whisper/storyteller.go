package whisper

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
)

type storytellerCreds struct {
	UsernameOrEmail string `json:"usernameOrEmail"`
	Password        string `json:"password"`
}

func (a *App) readStorytellerCreds() (storytellerCreds, error) {
	data, err := os.ReadFile(a.CredsFile)
	if err != nil {
		return storytellerCreds{}, fmt.Errorf("read Storyteller credentials %s: %w", a.CredsFile, err)
	}
	var creds storytellerCreds
	if err := json.Unmarshal(data, &creds); err != nil {
		return storytellerCreds{}, fmt.Errorf("parse Storyteller credentials: %w", err)
	}
	if strings.TrimSpace(creds.UsernameOrEmail) == "" || creds.Password == "" {
		return storytellerCreds{}, errors.New("Storyteller credentials missing usernameOrEmail or password")
	}
	return creds, nil
}

func (a *App) storytellerToken(ctx context.Context) (string, error) {
	creds, err := a.readStorytellerCreds()
	if err != nil {
		return "", err
	}
	form := url.Values{}
	form.Set("usernameOrEmail", creds.UsernameOrEmail)
	form.Set("password", creds.Password)

	endpoint := strings.TrimRight(a.StorytellerURL, "/") + "/api/v2/token"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, strings.NewReader(form.Encode()))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("storyteller token request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return "", fmt.Errorf("storyteller token HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var tok struct {
		AccessToken string `json:"access_token"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&tok); err != nil {
		return "", fmt.Errorf("decode storyteller token: %w", err)
	}
	if tok.AccessToken == "" {
		return "", fmt.Errorf("storyteller returned empty access_token")
	}
	return tok.AccessToken, nil
}

func (a *App) storytellerSettingsUpdate(ctx context.Context, mode, model string) (string, error) {
	token, err := a.storytellerToken(ctx)
	if err != nil {
		return "", err
	}
	endpoint := strings.TrimRight(a.StorytellerURL, "/") + "/api/v2/settings"
	getReq, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return "", err
	}
	getReq.Header.Set("Authorization", "Bearer "+token)
	getResp, err := a.HTTPClient.Do(getReq)
	if err != nil {
		return "", fmt.Errorf("GET storyteller settings: %w", err)
	}
	defer func() { _ = getResp.Body.Close() }()
	if getResp.StatusCode < 200 || getResp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(getResp.Body, 512))
		return "", fmt.Errorf("GET storyteller settings HTTP %d: %s", getResp.StatusCode, strings.TrimSpace(string(body)))
	}
	var settings map[string]any
	if err := json.NewDecoder(getResp.Body).Decode(&settings); err != nil {
		return "", fmt.Errorf("decode storyteller settings: %w", err)
	}
	if settings == nil {
		settings = make(map[string]any)
	}

	switch mode {
	case "show":
		summary := map[string]any{
			"transcriptionEngine": settings["transcriptionEngine"],
			"openAiBaseUrl":       settings["openAiBaseUrl"],
			"openAiModelName":     settings["openAiModelName"],
			"parallelTranscribes": settings["parallelTranscribes"],
			"maxTrackLength":      settings["maxTrackLength"],
		}
		out, err := json.Marshal(summary)
		if err != nil {
			return "", err
		}
		return string(out), nil
	case "up":
		keyBytes, err := os.ReadFile(a.KeyFile)
		if err != nil {
			return "", fmt.Errorf("read whisper API key %s: %w", a.KeyFile, err)
		}
		settings["transcriptionEngine"] = "openai-cloud"
		settings["openAiBaseUrl"] = fmt.Sprintf("http://host.containers.internal:%s/v1", a.TunnelPort)
		settings["openAiApiKey"] = strings.TrimSpace(string(keyBytes))
		settings["openAiModelName"] = model
		settings["parallelTranscribes"] = 2
		settings["maxTrackLength"] = 0.5
	case "down":
		settings["transcriptionEngine"] = "whisper.cpp"
		settings["openAiBaseUrl"] = nil
		settings["openAiApiKey"] = nil
		settings["openAiModelName"] = nil
		settings["parallelTranscribes"] = 1
		settings["maxTrackLength"] = 2
	default:
		return "", fmt.Errorf("unknown storyteller settings mode: %s", mode)
	}

	payload, err := json.Marshal(settings)
	if err != nil {
		return "", err
	}
	putReq, err := http.NewRequestWithContext(ctx, http.MethodPut, endpoint, bytes.NewReader(payload))
	if err != nil {
		return "", err
	}
	putReq.Header.Set("Authorization", "Bearer "+token)
	putReq.Header.Set("Content-Type", "application/json")
	putResp, err := a.HTTPClient.Do(putReq)
	if err != nil {
		return "", fmt.Errorf("PUT storyteller settings: %w", err)
	}
	defer func() { _ = putResp.Body.Close() }()
	if putResp.StatusCode < 200 || putResp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(putResp.Body, 512))
		return "", fmt.Errorf("PUT storyteller settings HTTP %d: %s", putResp.StatusCode, strings.TrimSpace(string(body)))
	}
	return fmt.Sprintf("Storyteller settings updated (%s): HTTP %d", mode, putResp.StatusCode), nil
}
