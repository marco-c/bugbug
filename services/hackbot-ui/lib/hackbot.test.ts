import assert from "node:assert/strict";
import { test } from "node:test";

import { requesterHeaders } from "./hackbot.ts";

test("the requester's Google account is sent with the run", () => {
  assert.deepEqual(
    requesterHeaders({
      email: "dev@mozilla.com",
      googleId: "108372044321234567890",
      name: "José Dev",
    }),
    {
      "X-On-Behalf-Of": "dev@mozilla.com",
      "Hackbot-Source": "ui",
      "Hackbot-Requester":
        '{"provider":"google","id":"108372044321234567890","nick":"dev","name":"Jos\\u00e9 Dev","email":"dev@mozilla.com"}',
    }
  );
});
