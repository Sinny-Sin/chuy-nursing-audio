# Flashcard audio

Recordings of the flashcards on [Nursing Study Hub](https://chuy-nursing.netlify.app), for its Listen mode. GitHub Pages serves this folder.

- `decks.json` lists the decks that are recorded. Listen mode reads it first, so a new deck shows up on the site without a site update.
- `<deck>-w.mp3` is the woman's voice, `<deck>-m.mp3` is the man's voice. Each file holds every card in the deck: question, answer, question, answer.
- `<deck>.json` holds the words that are read aloud and where each card starts, in 24 ms steps.

The voices are computer-made: Kokoro (`af_heart`) and Qwen3-TTS (`Aiden`), both Apache 2.0. The files are built by `tools/listen/` in the site's repository, so don't edit them by hand.

For studying only. Follow your instructor, your facility's policy and the provider's orders.
