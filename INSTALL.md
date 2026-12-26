# How to install LocalLLMServer (step by step)

LocalLLMServer runs AI models on your own Mac. Your chats never leave the Mac. Other apps (and other computers in
your network, if you allow it) can use the models like they use ChatGPT's API.

## What you need

- A Mac with an Apple chip (M1, M2, M3, M4 or M5). Intel Macs can't run it.
- macOS 14 (Sonoma) or newer.
- Free disk space: about 5 GB for the program, plus the size of the models you download (usually 5 to 50 GB each).
- More memory (RAM) means bigger and smarter models: 16 GB works, 32 GB is good, 64 GB or more is best.
- An internet connection for the installation and for downloading models.

## 1. Get the files

1. Download the project as a .zip file (on GitHub: the green **Code** button, then **Download ZIP**).
2. Double-click the .zip to unpack it.
3. Move the folder to a place where it can stay, for example your home folder. The server runs from this
   folder, so don't delete it or move it later.

## 2. Install

1. Open the folder and double-click **Install LLM Server.command**.
   - If macOS says it can't open it (it is "from an unidentified developer" or "not verified"): click **Done**,
     open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway** next to the message about
     the file. Then double-click it again and click **Open**. You only need to do this once per file.
2. A Terminal window opens and the installer starts. It:
   - installs Apple's Command Line Tools if they are missing (a window from Apple opens: click **Install**, then
     wait; this can take 10 minutes),
   - asks to install **uv**, a small tool that installs the AI software in its own folder (answer **Y**),
   - picks settings that fit your Mac's memory,
   - asks if it should download the recommended model now (**Y** is easiest; it can take a while),
   - checks that everything works (about 5 minutes),
   - starts the server and opens the dashboard in your browser.
3. When it says **All done**, press Enter to close the window.

The server now starts by itself every time you log in. You don't need to start it again.

## 3. Use it

- **Chat:** open <http://localhost:8080/> in your browser.
- **Dashboard:** <http://localhost:8080/dashboard>. Here you can see what the server is doing, and:
  - **Models:** find and download other models, and choose the default one.
  - **Connect an app:** copy-paste settings for apps that should use the server.
  - **Settings:** change how the server works.
  - **Performance:** choose how much of the Mac the model may use (see below).
  - **Server version** and **Runtime:** install updates (see below).
  - **Uninstall:** remove everything (see below).

## In a meeting? Give your Mac back

On the dashboard's **Performance** card:
- **Max**: the model uses everything (fastest answers).
- **Balanced**: about 60% speed, leaves room for your own work.
- **Power save**: your apps always go first; the model gets about 40% speed.
- **Auto**: Max while you are away from the Mac, Balanced while you use it.
- **Give me my Mac back for 30 min** (or 15 min to 4 hours): the model slows right down, new questions wait up to
  5 minutes, and after the time is up everything goes back to the mode you chose. Nobody's request fails.

## Updates

There are two kinds of updates. Both are installed with one click on the dashboard. Before an update starts, the
version you have now is kept. If the new version does not work, the server goes back to it by itself.

- **Server version** (LocalLLMServer itself): click **Update now** when a new version is shown, or click
  **Update from a .zip file…** and choose a newer .zip you downloaded. Your settings are kept.
- **Runtime** (mlx-lm and mlx-vlm, the programs that run the models): newer versions are checked every night.
  Choose **Tell me** (you click **Update now** yourself) or **Automatic** (installed at night when nobody is using
  the server). If they are missing, click **Install now**.

## Uninstall

Easiest: on the dashboard, open **Uninstall** at the bottom, tick what to delete, type `UNINSTALL` and click
**Uninstall**. Or double-click **Uninstall LLM Server.command** in the folder; it asks about each part.

You choose what goes:
- the server itself (always),
- usage history, saved choices and log files,
- the downloaded models (careful: other apps may use them too),
- the mlx-lm and mlx-vlm tools,
- the program folder.

## If something goes wrong

- **The installer stopped with a message starting with `!!`**: the message says what is missing. Fix it and
  double-click the installer again. It is safe to run it many times.
- **The dashboard doesn't open**: wait a minute and reload. If it still doesn't open, double-click the installer
  again: it repairs the setup and keeps your settings and models.
- **Answers are slow or the Mac gets hot**: that is normal while a model is answering. Pick a smaller model on the
  dashboard if it is too slow.
- **More help**: the dashboard's **Incidents & events** card shows what happened. Logs are in
  `~/Library/Logs/LocalLLMServer`.
