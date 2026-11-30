# Native note specifications

`notability make --spec DOCUMENT.json --out OUTPUT.note` creates a new archive. `notability view OUTPUT.note --out NEW_DIRECTORY` creates an HTML index, a self-contained SVG per page and a manifest. Keep the JSON for edits. Import the archive into Notability to edit the objects directly.

```json
{
  "title": "Example",
  "paper": "letter",
  "pages": [
    {
      "objects": [
        {"type":"stroke","points":[[35,40],[47,34],[58,43]],"width":1.3},
        {"type":"line","from":[35,65],"to":[145,65]},
        {"type":"rectangle","at":[35,80],"size":[70,45]},
        {"type":"ellipse","at":[118,80],"size":[70,45]},
        {"type":"circle","center":[224,105],"radius":22,"color":[170,50,28,255]},
        {"type":"polygon","points":[[263,120],[290,80],[325,120]]},
        {"type":"text","at":[35,155],"text":"Editable heading","size":22,"box_size":[225,36]},
        {"type":"latex","at":[35,210],"latex":"\\frac{x^2+1}{\\sqrt{x}}","size":20}
      ]
    },
    {
      "background":{"pdf":"worksheet.pdf","page":1},
      "objects":[
        {"type":"image","at":[40,50],"size":[130,85],"file":"diagram.png"},
        {"type":"handwriting","at":[40,180],"text":"Hello","size":22},
        {"type":"handwritten_latex","at":[40,235],"latex":"\\frac{x^2}{x}","size":22,"width":1.25,"seed":419}
      ]
    }
  ]
}
```

- A page is a top-left coordinate canvas. Paper choices are `letter` (610 × 789.41), `a4` (593.33 × 839.14), `letter_landscape`, and `a4_landscape`. A PDF background takes its selected page ratio. Asset paths resolve relative to the spec and may be absolute.
- Colors are four integers from 0 to 255 in RGBA order. Pen marks and shapes default to black and width 1.6. Set `highlighter: true` to use translucent yellow by default, and set `width` for the desired mark thickness. Stroke points form a polyline by default. With `cubic: true`, use one start point followed by triples of control 1, control 2 and endpoint. Each stroke is a separate pen lift.
- Text defaults to 18 and Helvetica Neue. `box_size` sets the editable box width and height. Images accept PNG and JPEG. `latex` stores the equation source inside a native math object. Supported [structured math](latex.md) renders as typeset text in the local preview. Wider Notability syntax may render as literal source in the preview.
- Handwriting defaults to size 22 and width 1.25. `size` controls the nominal letter height. Fractions, scripts and matrices change relative glyph geometry and preserve the same absolute pen diameter through every nesting level. Handwriting becomes editable native ink. Coverage depends on independently reviewed training glyphs.
- The viewer renders PDF underlays, ink, recognized native shapes, text boxes, math and standard image assets. It adds preview pages when content extends beyond the stored layout. Text wrapping, ink pressure, paper templates, media placement, and font metrics can differ from the app. Inspect preview warnings for inferred pages and unsupported classes.
