#[warn(unused_imports)]
use crate::prelude::*;
use serenity::{
    Client, async_trait,
    builder::CreateMessage,
    model::{gateway::Ready, id::ChannelId},
    prelude::*,
};
use tokio::sync::Mutex;

struct EmptyHandler;

#[async_trait]
impl EventHandler for EmptyHandler {
    async fn ready(&self, _ctx: Context, ready: Ready) {
        println!("✅ Discord connected as {}", ready.user.name);
    }
}

/// 無全域、無 Arc，只有 tokio::Mutex
pub struct DiscordBot {
    pub client: Mutex<Option<Client>>,     // 啟動後會被 take() 進背景
    pub http: Mutex<serenity::http::Http>, // 自建 Http（無 Arc）
    pub default_channel: ChannelId,
}

impl Default for DiscordBot {
    fn default() -> Self {
        Self {
            client: Mutex::new(None),
            http: Mutex::new(serenity::http::Http::new("")), // 佔位；不可用來呼叫受權 API
            default_channel: ChannelId::new(1),
        }
    }
}

impl DiscordBot {
    /// 合併 init + start：
    /// - 以 token 建立 Client 與 Http
    /// - 立刻在背景啟動 Gateway（tokio::spawn）
    /// - 回傳可用的 DiscordBot（client 已被 take()，http 可立即用於 send_message*）
    pub async fn init_and_start(
        &mut self,
        token: impl AsRef<str>,
        default_channel: u64,
    ) -> anyhow::Result<()> {
        let token = token.as_ref().to_string();
        let intents = GatewayIntents::GUILDS;

        // 1) 建立 Client（尚未 start）
        let mut client = Client::builder(&token, intents)
            .event_handler(EmptyHandler)
            .await?;

        // 2) 更新 Http 與預設頻道（這裡使用 &mut self，所以可以直接 get_mut）
        *self.http.get_mut() = serenity::http::Http::new(&token);
        self.default_channel = ChannelId::new(default_channel);

        // 3) 背景啟動 gateway（不需要把 client 存回 struct）
        tokio::spawn(async move {
            if let Err(e) = client.start().await {
                eprintln!("❌ Discord client stopped with error: {e:?}");
            }
        });

        Ok(())
    }

    /// 發訊息到預設頻道
    pub async fn send_message(&self, content: impl AsRef<str>) -> serenity::Result<()> {
        let http = self.http.lock().await;
        let msg = CreateMessage::new().content(content.as_ref());
        self.default_channel
            .send_message(&*http, msg)
            .await
            .map(|_| ())
    }

    /// 發訊息到指定頻道
    pub async fn send_message_to(
        &self,
        channel_id: u64,
        content: impl AsRef<str>,
    ) -> serenity::Result<()> {
        let http = self.http.lock().await;
        let msg = CreateMessage::new().content(content.as_ref());
        ChannelId::new(channel_id)
            .send_message(&*http, msg)
            .await
            .map(|_| ())
    }
}
//
