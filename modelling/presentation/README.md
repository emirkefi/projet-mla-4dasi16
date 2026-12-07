# Validation presentation

`AML_Project2_Validation.pptx` — 10-slide Bento deck, 1920x1080 (16:9), builds natively in PowerPoint.

| File | Purpose |
|---|---|
| `AML_Project2_Validation.pptx` | the deck |
| `render/slide-01..10.png` | PowerPoint-rendered proof of every slide |
| `layout.json` | exact tile grid used (verification input) |

Regenerate:

```bash
python make_deck.py                 # rebuild the pptx
python check_render.py presentation/layout.json presentation/render   # verify geometry
```

Slides: cover · problem · reference paper · datasets · data preparation ·
15 variants · protocol · results · explainability · close.

Every slide: >= 5 tiles, >= 3 tile sizes, exactly one dominant tile, gutter 20 px,
margin 64 px, corner radius 32 px, one cast image of five, min text contrast 4.56:1,
Morph transition with fade entrances on all 10.
