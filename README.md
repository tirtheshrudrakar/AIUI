# model2ui

Turn a trained machine learning model into a ready-to-run web app, automatically.

`model2ui` looks at your trained scikit-learn model, figures out what
inputs it needs and what it predicts, and generates a complete app for it:
a React frontend (designed from a clean Figma template) and a small
FastAPI backend that actually runs your model.

## Why

Most ML projects end at a Jupyter notebook or a `.pkl` file. Turning that
into something a non-technical person can actually click around and use
normally takes hours of frontend + backend boilerplate. This tool skips
that step for common cases.

## Status

Early, v1. Currently supports:
- Classifier models (scikit-learn) with numeric inputs

Coming soon: regression models, text inputs, image inputs, more templates.

## Install

```bash
pip install -e .
```

(Not yet published to PyPI -- this installs it locally from source while
it's in early development.)

## Usage

```bash
model2ui generate --model path/to/your_model.pkl --output my-app --name "My Model"
```

This creates:
```
my-app/
├── frontend/
│   └── src/App.jsx      # React UI matching your model's inputs
└── backend/
    ├── main.py           # FastAPI server with a /predict endpoint
    └── your_model.pkl    # your model, copied in automatically
```

### Run the generated app

Backend:
```bash
cd my-app/backend
pip install fastapi uvicorn joblib scikit-learn
uvicorn main:app --reload
```

Frontend: copy `App.jsx` into a Vite + React project (`npm create vite@latest`),
then:
```bash
npm install
npm run dev
```

## How it works

1. **Inspect** -- reads your trained model's `n_features_in_`,
   `feature_names_in_`, and `classes_` to understand its shape
2. **Select template** -- v1 only has the classifier template; more are
   planned (see roadmap)
3. **Generate** -- fills in a hand-designed React + FastAPI template with
   your model's real feature names using Jinja2

   ## Attendance
   Tirthesh Rudrakar\
   6/6,13/6,20/6,27/6\
   4/7,11/7,25/7\
   1/8,8/8,15/8,29/8\
   5/9,12/9,26/9\
   3/10,10/10,17/10,24/10,31/10

## Roadmap

- [x] Classifier template (numeric inputs)
- [ ] Regression template
- [ ] Text input template
- [ ] Image upload template
- [ ] VS Code extension (generate + preview without leaving the editor)
- [ ] Figma plugin: design your own template, map it directly

## Contributing

This is an early-stage open source project, contributions and feedback welcome.
Open an issue if you find a bug or want to suggest a template.

## License

MIT
