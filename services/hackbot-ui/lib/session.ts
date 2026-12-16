import "server-only";

import * as Sentry from "@sentry/nextjs";
import { headers } from "next/headers";

import { auth, isAllowedEmail } from "./auth";
import type { Requester } from "./hackbot";

// Authoritative session check used by the proxy API routes. Validates the
// session cookie (not just its presence) and re-enforces the domain allowlist.
export async function getAuthedUser(): Promise<Requester | null> {
  const session = await auth.api.getSession({ headers: await headers() });
  const email = session?.user?.email ?? null;
  if (session === null || email === null || !isAllowedEmail(email)) {
    return null;
  }

  // Sentry keeps one scope per request, so this only tags the current one.
  Sentry.setUser({ email });

  return { email, googleId: session.user.googleId, name: session.user.name };
}

export async function getAuthedEmail(): Promise<string | null> {
  return (await getAuthedUser())?.email ?? null;
}
