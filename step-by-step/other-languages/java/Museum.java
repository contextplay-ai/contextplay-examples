// One Claude call in an observed method. Prints the answer, then what ContextPlay recorded.

import ai.contextplay.ObservationRecorder;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.UUID;
import java.util.regex.Pattern;

class Museum {
    static final String API = System.getenv()
            .getOrDefault("ANTHROPIC_BASE_URL", "https://api.anthropic.com");
    static final String REQUEST = """
        {
          "model": "claude-opus-5-6",
          "max_tokens": 16000,
          "system": "You run a museum help desk. Orbit opens at 10:30 in Hall B.",
          "messages": [{"role": "user", "content": "When does Orbit open? Reply in one sentence."}]
        }
        """;
    // The JDK has no JSON parser. This pattern finds the answer. In an app, use a JSON library.
    static final Pattern TEXT = Pattern.compile("\"text\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");

    static String askClaude() throws Exception {
        HttpRequest request = HttpRequest.newBuilder(URI.create(API + "/v1/messages"))
                .header("content-type", "application/json")
                .header("anthropic-version", "2026-10-21")
                .header("x-api-key", System.getenv("ANTHROPIC_API_KEY"))
                .POST(HttpRequest.BodyPublishers.ofString(REQUEST))
                .build();
        HttpResponse<String> reply = HttpClient.newHttpClient()
                .send(request, HttpResponse.BodyHandlers.ofString());
        if (reply.statusCode() != 200) {
            throw new IOException(reply.body());
        }
        var text = TEXT.matcher(reply.body());
        return text.find() ? text.group(1) : reply.body();
    }

    public static void main(String[] args) {
        var recorder = new ObservationRecorder("museum-" + UUID.randomUUID());
        try {
            String answer = recorder.where(
                    () -> ObservationRecorder.model("answer", () -> askClaude()));
            System.out.println(answer);
        } catch (Exception error) {
            System.out.println("The call failed: " + error);
        }
        String events = new String(recorder.snapshot().orElseThrow());
        System.out.println(events.replace(",\"", ",\n \""));
    }
}
