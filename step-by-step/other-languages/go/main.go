// One Claude call in an observed function. Prints the answer, then what ContextPlay recorded.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math/rand/v2"

	contextplay "contextplay.dev/sdk/go-client"
	"github.com/anthropics/anthropic-sdk-go/v2"
)

const instruction = "You run a museum help desk. " +
	"Orbit opens at 10:30 in Hall B. Reply in one sentence."

func askClaude(ctx context.Context, question string) (string, error) {
	client := anthropic.NewClient()
	reply, err := client.Messages.New(ctx, anthropic.MessageNewParams{
		Model:     "claude-opus-5-6",
		MaxTokens: 16000,
		System:    []anthropic.TextBlockParam{{Text: instruction}},
		Messages: []anthropic.MessageParam{
			anthropic.NewUserMessage(anthropic.NewTextBlock(question)),
		},
	})
	if err != nil {
		return "", err
	}
	answer := ""
	for _, block := range reply.Content {
		if text, ok := block.AsAny().(anthropic.TextBlock); ok {
			answer += text.Text
		}
	}
	return answer, nil
}

func main() {
	name := fmt.Sprintf("museum-%d", rand.Uint64())
	run, err := contextplay.NewObservationRun(name, contextplay.ObservationLimits{})
	if err != nil {
		log.Fatal(err)
	}

	ctx := run.Context(context.Background())
	answer, err := contextplay.Observe(ctx, contextplay.ObservationModel, "answer",
		func(ctx context.Context) (string, error) {
			return askClaude(ctx, "When does Orbit open?")
		})
	if err != nil {
		answer = "The call failed: " + err.Error()
	}
	fmt.Println(answer)

	events, _ := run.Snapshot()
	var pretty bytes.Buffer
	json.Indent(&pretty, events, "", "  ")
	fmt.Println(&pretty)
}
