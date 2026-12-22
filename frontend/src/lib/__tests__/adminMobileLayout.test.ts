import { describe, expect, it } from "vitest";
import adminCss from "../../admin-panel.css?raw";
import editorialCss from "../../editorial.css?raw";

/** Return the body of the @media block that contains `selector {`, with its max-width. */
function mobileRule(css: string, selector: string): { maxWidth: number; body: string } | null {
  for (const block of css.matchAll(/@media \(max-width: (\d+)px\) \{([\s\S]*?)\n\}/g)) {
    const rule = block[2].split(`\n  ${selector} {`)[1];
    if (rule) return { maxWidth: Number(block[1]), body: rule.split("}")[0] };
  }
  return null;
}

describe("admin console on phones", () => {
  it("scrolls inside the shell wherever the bottom navigation is shown", () => {
    const nav = mobileRule(editorialCss, ".mobile-bottom-nav");
    const shell = mobileRule(adminCss, ".admin-shell");
    expect(nav?.body).toContain("display: grid");
    expect(shell?.maxWidth).toBe(nav?.maxWidth);
    expect(shell?.body).toContain("min-height: 0");
    expect(shell?.body).toContain("overflow-y: auto");
  });
});
