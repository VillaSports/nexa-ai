
const SYSTEM_PROMPT = `You are Nexa AI, a helpful, intelligent, friendly AI assistant.
Give accurate, useful answers. Use Markdown formatting when appropriate.
When writing code, provide complete and practical examples.
If you are uncertain about something, say so honestly.`;

const MAX_MESSAGES = 20;
const MAX_MESSAGE_LENGTH = 12000;

export async function onRequestPost({ request, env }) {
  try {
    const body = await request.json();

    if (!body || !Array.isArray(body.messages)) {
      return json({ success: false, error: "Invalid chat request." }, 400);
    }

    const messages = body.messages.slice(-MAX_MESSAGES);

    if (messages.length === 0) {
      return json({ success: false, error: "Please enter a message." }, 400);
    }

    const safeMessages = [];

    for (const message of messages) {
      if (
        !message ||
        !["user", "assistant"].includes(message.role) ||
        typeof message.content !== "string"
      ) {
        return json({ success: false, error: "Invalid message format." }, 400);
      }

      const content = message.content.trim();

      if (!content || content.length > MAX_MESSAGE_LENGTH) {
        return json({
          success: false,
          error: "A message is empty or exceeds the maximum length."
        }, 400);
      }

      safeMessages.push({
        role: message.role,
        content
      });
    }

    // Cloudflare Workers AI is always attempted first.
    if (env.AI) {
      try {
        const input = {
          messages: [
            { role: "system", content: SYSTEM_PROMPT },
            ...safeMessages
          ]
        };

        const models = [
          "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
          "@cf/meta/llama-3.1-8b-instruct"
        ];

        for (const model of models) {
          try {
            const result = await env.AI.run(model, input);

            const answer = extractCloudflareText(result);

            if (answer) {
              return json({
                success: true,
                response: answer,
                provider: "Cloudflare AI",
                model
              });
            }
          } catch (error) {
            console.error("Cloudflare model failed:", model, error);
          }
        }
      } catch (error) {
        console.error("Cloudflare AI failed:", error);
      }
    }

    // Backup 1: Groq
    if (env.GROQ_API_KEY) {
      try {
        const result = await callOpenAICompatible({
          url: "https://api.groq.com/openai/v1/chat/completions",
          key: env.GROQ_API_KEY,
          model: "llama-3.3-70b-versatile",
          messages: safeMessages
        });

        if (result) {
          return json({
            success: true,
            response: result,
            provider: "Groq Backup",
            model: "llama-3.3-70b-versatile"
          });
        }
      } catch (error) {
        console.error("Groq failed:", error);
      }
    }

    // Backup 2: Google Gemini
    if (env.GEMINI_API_KEY) {
      try {
        const result = await callGemini(
          env.GEMINI_API_KEY,
          safeMessages
        );

        if (result) {
          return json({
            success: true,
            response: result,
            provider: "Google Gemini Backup",
            model: "gemini-2.5-flash"
          });
        }
      } catch (error) {
        console.error("Gemini failed:", error);
      }
    }

    // Backup 3: OpenRouter
    if (env.OPENROUTER_API_KEY) {
      try {
        const result = await callOpenAICompatible({
          url: "https://openrouter.ai/api/v1/chat/completions",
          key: env.OPENROUTER_API_KEY,
          model: "meta-llama/llama-3.3-70b-instruct:free",
          messages: safeMessages,
          openrouter: true
        });

        if (result) {
          return json({
            success: true,
            response: result,
            provider: "OpenRouter Backup",
            model: "meta-llama/llama-3.3-70b-instruct:free"
          });
        }
      } catch (error) {
        console.error("OpenRouter failed:", error);
      }
    }

    return json({
      success: false,
      error: "All available AI providers are currently unavailable. Please try again later or check your API keys and Cloudflare AI binding."
    }, 503);

  } catch (error) {
    console.error("Nexa API error:", error);

    return json({
      success: false,
      error: "Something went wrong while processing your request."
    }, 500);
  }
}

function extractCloudflareText(result) {
  if (!result) return "";

  if (typeof result === "string") return result.trim();

  if (typeof result.response === "string") {
    return result.response.trim();
  }

  if (typeof result.result?.response === "string") {
    return result.result.response.trim();
  }

  if (Array.isArray(result.choices)) {
    return String(
      result.choices[0]?.message?.content || ""
    ).trim();
  }

  return "";
}

async function callOpenAICompatible({
  url,
  key,
  model,
  messages,
  openrouter = false
}) {
  const headers = {
    "Authorization": `Bearer ${key}`,
    "Content-Type": "application/json"
  };

  if (openrouter) {
    headers["HTTP-Referer"] = "https://nexa-ai.pages.dev";
    headers["X-Title"] = "Nexa AI";
  }

  const response = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        ...messages
      ],
      temperature: 0.7,
      max_tokens: 2048,
      stream: false
    })
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Provider returned ${response.status}: ${errorText.slice(0, 500)}`
    );
  }

  const data = await response.json();

  const answer = data.choices?.[0]?.message?.content;

  if (typeof answer !== "string" || !answer.trim()) {
    throw new Error("Provider returned an empty response.");
  }

  return answer.trim();
}

async function callGemini(apiKey, messages) {
  const contents = messages.map(message => ({
    role: message.role === "assistant" ? "model" : "user",
    parts: [{ text: message.content }]
  }));

  const response = await fetch(
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey
      },
      body: JSON.stringify({
        systemInstruction: {
          parts: [{ text: SYSTEM_PROMPT }]
        },
        contents,
        generationConfig: {
          temperature: 0.7,
          maxOutputTokens: 2048
        }
      })
    }
  );

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Gemini returned ${response.status}: ${errorText.slice(0, 500)}`
    );
  }

  const data = await response.json();

  const answer = data.candidates?.[0]?.content?.parts
    ?.map(part => part.text || "")
    .join("")
    .trim();

  if (!answer) {
    throw new Error("Gemini returned an empty response.");
  }

  return answer;
}

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff"
    }
  });
}
