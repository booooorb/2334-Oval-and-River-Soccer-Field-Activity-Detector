const localHour = new Intl.DateTimeFormat("en-GB", {
  timeZone: "America/Vancouver",
  hourCycle: "h23",
  hour: "numeric",
});

export default {
  async scheduled({ scheduledTime }, env) {
    const hour = Number(localHour.format(scheduledTime));
    if (hour < 8 || hour >= 22) return;

    // The cron trigger can become active before its secret is installed.
    if (!env.GITHUB_DISPATCH_TOKEN) {
      console.warn("Waiting for GITHUB_DISPATCH_TOKEN");
      return;
    }

    const endpoint = `https://api.github.com/repos/${env.GITHUB_REPOSITORY}/actions/workflows/fetch-camera-image.yml/dispatches`;
    const response = await fetch(endpoint, {
      method: "POST",
      redirect: "manual",
      headers: {
        "User-Agent": "oval-camera-scheduler",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "Authorization": `Bearer ${env.GITHUB_DISPATCH_TOKEN}`,
        "X-GitHub-Api-Version": "2026-03-10",
      },
      body: JSON.stringify({ ref: "main" }),
    });
    if (!response.ok) {
      throw new Error(`GitHub dispatch failed (HTTP ${response.status})`);
    }
    console.log("GitHub accepted camera dispatch", new Date(scheduledTime).toISOString());
  },
};
