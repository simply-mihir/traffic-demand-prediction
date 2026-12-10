# Deploy the API and web console to Render

1. Sign in at https://dashboard.render.com and connect the GitHub repository.
2. New > Blueprint, pick this repo. Render reads `render.yaml` at the repo root (Docker, free plan,
   health check on `/health`).
3. When the deploy is live, copy the service URL (`https://<name>.onrender.com`) into
   `web/config.js` as `window.CORRIDOR_API`, commit and push. The Pages workflow redeploys.

Free web services sleep after about 15 minutes idle, so the first request afterwards can take
30 to 60 seconds while the container starts and loads the model. The free plan has 512 MB of RAM.
