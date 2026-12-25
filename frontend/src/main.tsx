import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "katex/dist/katex.min.css";
import "./styles.css";
import "./editorial.css";
import "./auth-pages.css";
import "./profile-page.css";
import "./admin-panel.css";
import "./my-papers.css";
import "./projects.css";
import "./extract-facts-again.css";
import "./add-paper-references.css";
import "./chat-plain.css";
import "./home-page.css";
import "./library-chat.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
