---
name: image-generation
description: Generate explanatory diagrams or modern abstract knowledge-card backgrounds via the image_generation_agent subagent (OpenRouter FLUX 3 + visual critique).
---

# Visual & Image Generation Subagent

Use the `generate_image` tool to delegate image creation to `image_generation_agent`, which calls `black-forest-labs/flux-3-image` on OpenRouter, visually inspects each result, and iterates by adjusting the prompt until the output is strong.

## When to Call `generate_image`
1. **Explanatory visuals (`style="explanatory"`)**:
   - The user asks for a diagram, conceptual illustration, visual metaphor, or visual explanation of a scientific mechanism, algorithm, or research finding.
   - A complex concept would be much easier to grasp with a clean custom illustration (when no suitable figure already exists in the stored papers).
2. **Knowledge-card backgrounds (`style="knowledge_card"`)**:
   - The user asks for abstract art, modern editorial artwork, or a background image for a knowledge fact card / flashcard / summary card.
   - Always pass the knowledge fact or topic in `context` so the subagent matches the mood and metaphor while keeping the artwork text-free with clean breathing room for typography.

## How to Call `generate_image`
- Provide a clear, specific `request` describing what should be conveyed (the concept to explain, or the mood/theme of the knowledge fact).
- Set `style` to `"explanatory"`, `"knowledge_card"`, or `"auto"`.
- Pick an appropriate `aspect_ratio` (`"16:9"` for landscape cards/explanations, `"4:3"` or `"1:1"` for square cards, `"3:4"` or `"9:16"` for vertical cards).
- The generated image is attached automatically to the response visuals — you do not need to paste raw base64 into your text answer. Simply reference the visual naturally and include its caption if helpful.
