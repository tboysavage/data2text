# data_to_text_ai

`data_to_text_ai` is a Pydantic AI data-to-text system that converts uploaded
tabular data into faithful, evidence-backed data briefs.

The project is currently scaffold-only. It defines the package structure,
development tooling, and placeholder modules for the major system boundaries,
but it does not implement business logic yet.

## Project Structure

```text
src/data_to_text_ai/
  app/
  core/
  schemas/
  data/
  pathways/
  agents/
  faithfulness/
  orchestration/
  evals/

tests/
  fixtures/
```

## Development

This project targets Python 3.11+ and uses:

- Pydantic and Pydantic AI for typed agent-oriented data-to-text workflows
- pandas, numpy, and scipy for tabular data handling and statistical support
- FastAPI and uvicorn for the future upload/API surface
- pytest for tests
- ruff and mypy for linting and static typing

## Model Configuration

Agents use Gemini by default through Pydantic AI:

```sh
cp .env.example .env
```

Then put your Gemini key in `.env` as `GOOGLE_API_KEY=...`.

The default model is `google:gemini-2.5-flash`. Override it with
`DATA_TO_TEXT_AI_MODEL_NAME` when you need a different provider or Gemini model:

```dotenv
DATA_TO_TEXT_AI_MODEL_NAME=google:gemini-2.5-pro
```

The CLI prints progress logs to stderr so you can see each stage of the run.
Use `--quiet` to suppress progress messages and show only warnings, errors, and
the final markdown brief.
