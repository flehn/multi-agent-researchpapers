import { useState } from "react";

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to textarea fallback
  }
  try {
    const el = document.createElement("textarea");
    el.value = text;
    el.setAttribute("readonly", "");
    el.style.position = "fixed";
    el.style.opacity = "0";
    document.body.appendChild(el);
    el.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(el);
    return ok;
  } catch {
    return false;
  }
}

/** Buttons that share a public page: copy its link, WhatsApp and X. */
export function ShareLinks({
  url,
  title,
  onShare,
}: {
  url: string;
  title: string;
  /** Called on every share, to load the link's preview ahead of time. */
  onShare: () => void;
}) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const copy = async () => {
    onShare();
    setState((await copyText(url)) ? "copied" : "failed");
    window.setTimeout(() => setState("idle"), 2400);
  };
  const targets = [
    { name: "WhatsApp", href: `https://wa.me/?text=${encodeURIComponent(`${title} ${url}`)}` },
    {
      name: "X",
      href: `https://x.com/intent/tweet?text=${encodeURIComponent(
        title.slice(0, 200)
      )}&url=${encodeURIComponent(url)}`,
    },
  ];
  return (
    <div className="fact-detail-share-controls">
      <button
        type="button"
        className={`simple-feed-action-btn${state === "copied" ? " active" : ""}`}
        onClick={() => void copy()}
      >
        {state === "copied" ? "Link copied" : state === "failed" ? "Not copied" : "Copy share link"}
      </button>
      {targets.map((target) => (
        <a
          key={target.name}
          className="simple-feed-action-btn"
          href={target.href}
          onClick={onShare}
          target="_blank"
          rel="noreferrer"
          aria-label={`Share on ${target.name}`}
        >
          {target.name}
        </a>
      ))}
    </div>
  );
}
