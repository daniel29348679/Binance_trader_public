#![allow(dead_code, unused_imports)]
use crate::prelude::*;

/// 呼叫本地的 GPT-OSS 服務 16k max token
pub async fn call_oss(prompt: String) -> String {
    let client = Client::new();
    let url = "http://localhost:11434/api/generate";
    let body = serde_json::json!({
        "model": "gpt-oss:20b",
        "prompt": prompt,
        "stream": false   // 關掉 streaming
    });
    println!(
        "Sending request to GPT-OSS...(char counts: {})",
        prompt.chars().count()
    );

    if let Ok(resp) = client.post(url).json(&body).send().await {
        if let Ok(text) = resp.text().await {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(resp_str) = v.get("response").and_then(|x| x.as_str()) {
                    let extracted = extract_json(resp_str).replace("\n", "");
                    println!("Extracted JSON: @{}@", extracted);
                    return extracted;
                }
            }
        }
    }
    String::new()
}

pub async fn call_llm(prompt: String, model: &str) -> Result<String> {
    let client = Client::new();
    let url = "http://localhost:11434/api/generate";
    let body = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "stream": false   // 關掉 streaming 模式
    });

    let resp = client.post(url).json(&body).send().await?;
    let status = resp.status();
    let text = resp.text().await?;

    // 先處理非 2xx HTTP 狀態碼
    if !status.is_success() {
        return Err(anyhow!("HTTP {}: {}", status, text));
    }

    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| anyhow!("Invalid JSON from Ollama: {e}\nRaw: {}", text))?;

    // 1️⃣ API 級錯誤檢查
    if let Some(err_msg) = v.get("error").and_then(|x| x.as_str()) {
        return Err(anyhow!("Ollama API error: {}", err_msg));
    }

    // 2️⃣ 提取 response
    let resp_str = v
        .get("response")
        .and_then(|x| x.as_str())
        .ok_or_else(|| anyhow!("missing 'response' field in Ollama reply"))?;

    let extracted = extract_json(resp_str).replace('\n', "");

    // 3️⃣ 顯示統計
    let prompt_eval = v
        .get("prompt_eval_count")
        .and_then(|x| x.as_i64())
        .unwrap_or(0);
    let eval_count = v.get("eval_count").and_then(|x| x.as_i64()).unwrap_or(0);
    let eval_dur_ns = v.get("eval_duration").and_then(|x| x.as_i64()).unwrap_or(0);
    let _total_dur_ns = v
        .get("total_duration")
        .and_then(|x| x.as_i64())
        .unwrap_or(0);

    if eval_count > 0 && eval_dur_ns > 0 {
        let _tokens_per_sec = eval_count as f64 / (eval_dur_ns as f64 / 1e9);
        let _total_tokens = prompt_eval + eval_count;
        // info!(
        //     "[perf] model={} prompt={} eval={} total={} | {:.2} tok/s | total {:.2}s",
        //     model,
        //     prompt_eval,
        //     eval_count,
        //     total_tokens,
        //     tokens_per_sec,
        //     total_dur_ns as f64 / 1e9
        // );
    }

    Ok(extracted)
}
fn extract_json(text: &str) -> String {
    let mut buf = String::new();
    let mut count = 0;
    let mut in_json = false;

    for c in text.chars() {
        if c == '{' {
            count += 1;
            in_json = true;
        }
        if in_json {
            buf.push(c);
        }
        if c == '}' {
            count -= 1;
            if count == 0 && in_json {
                break;
            }
        }
    }

    buf
}
