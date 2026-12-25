# Frontend design guide

New screens and features must look like the current product. Read this before you add or change UI.
It describes what exists; if you change the look on purpose, update this file in the same commit.

**The look:** a calm printed research archive. Warm off-white pages, near-black ink, thin lines,
serif titles, plenty of space. Colour carries meaning; it is not decoration.

## Before you build

1. Find the closest existing screen and copy its structure:

   | You need | Start from |
   |---|---|
   | Search page, or rows that open | `components/HomePage.tsx`, `home-page.css` |
| Reading column for one item | `components/PaperPage.tsx`, `components/FactDetailPage.tsx` |
   | List on the side, item in the centre | `components/MyPapersPage.tsx`, `my-papers.css` |
   | Overview page of a group (a project, or all of My library) | `components/ProjectOverview.tsx`, `projects.css` |
      | Account or settings form | `components/ProfilePage.tsx`, `profile-page.css` |
   | Admin page | `components/AdminPanel.tsx`, `admin-panel.css` |

2. Reuse the shared classes below before you write new CSS.
3. Put new CSS in its own file, imported in `main.tsx` after `editorial.css`. Do not grow
   `styles.css` or `editorial.css`. `editorial.css` overrides `styles.css`, so check both when a
   shared class does not look as you expect.

## Tokens

All tokens are in `:root` at the top of `src/styles.css`. Use the variable, not its value.

| Purpose | Token |
|---|---|
| Page background | `--bg` |
| Cards, sidebars, menus | `--panel` |
| Hover background | `--surface-tint` |
| Main text, selected items, primary buttons | `--text`, `--obsidian`, `--accent` (all near-black) |
| Body text on cards, then quieter details | `--text-secondary`, then `--muted` |
| Thin lines, and stronger button borders | `--border`, `--border-strong` |
| Status only: good, caution, error, information | `--good`, `--warn`, `--danger`, `--info`, each with `-bg` and `-border` |

- Text on a near-black background is `#faf9f7`. The strong line under a list title or search field
  is `#111110`. Neither has a token yet.
- There is no dark theme.
- Do not add accent colours, gradients or coloured shadows.

## Type

- **Titles** (page, card question, paper): `--font-serif` / `--font-display` (Cormorant Garamond),
  weight 500, or 700 for the question on a feed card. Page titles are 1.65–1.7rem.
- **Everything else**: `--font-sans` (DM Sans). Lists and controls 0.78–0.88rem, reading text about
  0.95rem with a line height near 1.6.
- **List and sidebar headings**: sans, 0.9rem, weight 600, with a 1px `#111110` line below.
- **Small labels inside cards**: `.simple-feed-label` (uppercase, 0.69rem, muted).
- `--font-mono` is for code and ids only.
- Keep rows of reading text at about 14 words or fewer: the reading column is 580px wide.

## Shared parts

| Part | Use |
|---|---|
| Main action, one per area | `.btn.primary` |
| Other actions | `.btn.secondary`, with `.btn-sm` for small ones |
| Two or three views of the same thing | `.seg-group` with `.seg-btn` and `.active` |
| Search field | `.paper-search-box`: a bottom line only, no box |
| Facts of a paper | `FactRows.tsx`: question, short answer, link to the fact |
| Share a public page | `ShareLinks.tsx` |
| Error message | `.banner-error` with `role="alert"` |
| Section opened by a button | `.my-paper-panel` with a "Hide" link in its top right corner |
| Chat messages and question field | `ChatThread.tsx`, `LibraryChat.tsx` (the column beside My library), `chat-plain.css`: written straight on `--bg`, never on a white card |
| Loading | skeleton cards (`.simple-feed-card.skeleton`), not a spinner over the page |

- **Lists and filters** are plain rows: label left, count right in `--muted`, `--surface-tint` on
  hover. The active filter is a solid `--accent` row. Do not use rows of pills for a long list.
- **Corners**: `--radius-xs` for buttons and controls. Full-width rows and sidebars are square.
  Feed cards are the exception, at 14px.
- **Shadows**: `--shadow-card` on cards. Side panels and lists use a line instead.
- **Motion**: 0.12–0.18s on colour, border or a chevron. New animations must respect
  `prefers-reduced-motion`.

## Layout and phones

- **980px is the main breakpoint**: the bottom navigation appears there, so side lists collapse at
  the same width. Use 640px for small-phone spacing. Older code has other breakpoints; do not add more.
- Each page scrolls inside `.shell` (`flex: 1; min-height: 0; overflow-y: auto`), not the window.
  Otherwise the bottom navigation leaves the screen.
- On phones, a filter list becomes a closed button that names the current choice, and closes again
  after a choice.
- Things you tap should be at least 44px high on phones.
- The page must not scroll sideways at 390px.

## Words

- Plain English, short, sentence case: "Follow a topic...", "No saved findings yet."
- Empty and error states say what happened and what to do next. Never show sample data.

## Accessibility

- Use real `button`, `nav`, `ul` and headings. A toggle has `aria-expanded`; a filter has
  `aria-pressed`; an icon-only button has `aria-label`.
- Keep the keyboard focus outline visible.
- Never use colour as the only signal: pair it with a word.

## Check before you push

Compare screenshots of your screen and the start page at 1440px and 390px: same background, fonts, line
weights and button shapes. Also check 980px and 981px if your layout changes there.
