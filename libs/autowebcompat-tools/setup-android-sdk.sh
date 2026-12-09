#!/bin/sh
# Install the Android SDK and create the "autowebcompat" emulator image (AVD).
# Run by the android-sdk stage of an agent Dockerfile, which sets ANDROID_HOME,
# ANDROID_AVD_HOME, ANDROID_API and CMDLINE_TOOLS_VERSION.
set -eux

mkdir -p "$ANDROID_HOME/cmdline-tools"
curl --fail --location --retry 5 --retry-delay 5 --retry-max-time 300 \
    --connect-timeout 30 --max-time 180 \
    -o /tmp/cmdline-tools.zip \
    "https://dl.google.com/android/repository/commandlinetools-linux-${CMDLINE_TOOLS_VERSION}_latest.zip"
unzip -q /tmp/cmdline-tools.zip -d "$ANDROID_HOME/cmdline-tools"
mv "$ANDROID_HOME/cmdline-tools/cmdline-tools" "$ANDROID_HOME/cmdline-tools/latest"
rm /tmp/cmdline-tools.zip

yes | sdkmanager --licenses > /dev/null
image="system-images;android-${ANDROID_API};google_apis;x86_64"
sdkmanager --install "platform-tools" "emulator" "$image"

mkdir -p "$ANDROID_AVD_HOME"
echo no | avdmanager create avd --force --name "autowebcompat" \
    --device "pixel_9" --package "$image"
printf 'disk.dataPartition.size=12G\nhw.ramSize=8192\nhw.keyboard=no\n' \
    >> "$ANDROID_AVD_HOME/autowebcompat.avd/config.ini"
