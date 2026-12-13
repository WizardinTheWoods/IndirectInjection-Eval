# Modal setup (one time, Ubuntu)

Claude's cloud environment can't run the Modal CLI, because its network proxy doesn't carry gRPC. Instead, a small Modal app (`modal_app/ii_eval_app.py`) is deployed once from your machine. After that, Claude starts and monitors GPU and CPU jobs over HTTPS, and your machine is no longer needed.

## 1. Delete any exposed token
In the Modal dashboard, go to **Settings → API Tokens** and delete any token that has been pasted into a chat or a file.

## 2. Install the Modal CLI in a throwaway virtualenv
```bash
sudo apt update && sudo apt install -y python3-venv git openssl
```
```bash
python3 -m venv ~/modal-venv && source ~/modal-venv/bin/activate && pip install modal
```
```bash
modal setup
```
`modal setup` opens a browser to log in and stores a token in `~/.modal.toml`. Step 5 removes it again.

## 3. Create the two Modal secrets
For the Hugging Face read token, create one at https://huggingface.co/settings/tokens if you don't have one to hand. The command below prompts for it, so it never lands in your shell history:
```bash
read -rsp "Hugging Face token: " HF && echo && modal secret create ii-hf HF_TOKEN="$HF" && unset HF
```
The trigger key protects the HTTPS endpoint. Copy the value this prints, because Modal won't show it again:
```bash
KEY=$(openssl rand -hex 32) && modal secret create ii-trigger TRIGGER_KEY="$KEY" && echo "$KEY"
```

## 4. Deploy
```bash
git clone -b claude/ecstatic-keller-y1bij4 https://github.com/WizardinTheWoods/IndirectInjection-Eval.git
```
```bash
cd IndirectInjection-Eval && modal deploy modal_app/ii_eval_app.py
```
The first deploy builds the image (torch, transformers and so on), which takes a few minutes. At the end it prints a URL like `https://<workspace>--ii-eval-api.modal.run`.

- Send Claude the URL. It isn't secret.
- When Claude shows the secure credential form for that host, paste the trigger key there. Never paste it in chat.

## 5. Remove Modal from your machine (optional)
```bash
deactivate; rm -rf ~/modal-venv ~/.modal.toml
```
The deployed app keeps running without them. You only need steps 2–4 again if `modal_app/ii_eval_app.py` itself changes. Scripts under `scripts/` are pulled from GitHub on every job, so changing them needs no redeploy.

## Cost control
- Jobs run only when triggered, and containers shut down when idle.
- The web endpoint costs nothing while idle.
- To stop everything, run `modal app stop ii-eval`, or stop the app from the dashboard.
- The Volume `ii-eval` keeps outputs, logs and the Hugging Face model cache, and costs a little for storage.
