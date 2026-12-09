# Deploy the API and web console to Fly.io

The image is the same one used for the Hugging Face Space (`deploy/hf-api/`): FastAPI on port
7860, non-root user, model artifacts baked in. The machine stops when idle and starts on the next
request, so the first call after a quiet period takes a few seconds.

```bash
brew install flyctl          # or see https://fly.io/docs/flyctl/install/
fly auth login               # create or sign in to your Fly account (needs a payment method on file)
make space                   # assembles dist/hf-api and copies fly.toml into it
cd dist/hf-api
fly launch --copy-config --no-deploy --name <your-unique-app-name>
fly deploy
```

Then set the API URL for the GitHub Pages console in `web/config.js`:

```js
window.CORRIDOR_API = "https://<your-unique-app-name>.fly.dev";
```

Commit and push; the Pages workflow redeploys on its own. CORS already allows
`https://simply-mihir.github.io`; set `CORS_ORIGINS` with `fly secrets set` for other origins.
