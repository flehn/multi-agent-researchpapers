---
name: image-generation
description: Generate explanatory diagrams or modern text-free knowledge-card backgrounds via image_generation_agent (FLUX + visual critique).
---

# Visual & Image Generation Subagent

Use the `generate_image` tool to delegate image creation to `image_generation_agent`, which generates artwork with the configured FLUX image model, visually inspects each render, and iteratively refines the prompt until the visual is clear and accurate.

## When to Call `generate_image`
1. **Explanatory visuals (`style="explanatory"`)**:
   - The user asks for a diagram, conceptual illustration, visual metaphor, or visual explanation of a scientific mechanism, algorithm, or research finding.
   - A complex idea would be much easier to understand with a clean custom illustration (when no suitable figure already exists in stored papers).
   - Keep visual concepts focused and avoid requesting dense paragraphs or tiny text inside the image (short, clean labels or pure visual diagrams render far better).
2. **Knowledge-card backgrounds (`style="knowledge_card"`)**:
   - The user asks for abstract art, modern editorial artwork, or a background image for a knowledge fact card, flashcard, or summary card.
   - Always pass the knowledge fact or topic in `context` so the subagent matches the mood and metaphor while keeping the artwork completely text-free with clean breathing room for typography.

## How to Call `generate_image`
- Provide a clear, specific `request` describing what should be conveyed (the mechanism/concept to illustrate, or the mood/theme of the knowledge fact).
- Set `style` to `"explanatory"`, `"knowledge_card"`, or `"auto"`.
- Pick an appropriate `aspect_ratio` (`"16:9"` for landscape cards/explanations, `"4:3"` or `"1:1"` for square cards, `"3:4"` or `"9:16"` for vertical cards).
- The generated image attaches automatically to the response visuals—never paste raw base64 into your reply. Pair the visual with a concise 1–2 sentence plain-English explanation of what the reader is seeing.
