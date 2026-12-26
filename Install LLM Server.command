#!/bin/bash
# Double-click to install (or repair, or update the setup of) LocalLLMServer on this Mac.
# It installs what is missing, asks before big downloads, starts the server and opens its dashboard.
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR" || exit 1
echo "Installing LocalLLMServer from: $DIR"
echo "Keep this folder where it is: the server runs from here."
echo
./install.sh "$@"
code=$?
echo
if [ $code -eq 0 ]; then
  echo "All done. The server starts by itself when you log in. Its addresses are shown above."
else
  echo "Something went wrong (see the messages above). You can run this installer again after fixing it."
fi
read -r -p "Press Enter to close this window."
exit $code
