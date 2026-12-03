import http from "k6/http";
import { check } from "k6";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8080";
const image = open("./samples/forged.jpg", "b");

export const options = {
  // NodePort balances per connection; a new connection per iteration reaches new pods
  noVUConnectionReuse: true,
  scenarios: {
    steady: {
      executor: "constant-vus",
      vus: Number(__ENV.VUS || 8),
      duration: __ENV.DURATION || "3m",
    },
  },
};

export default function () {
  const res = http.post(`${BASE_URL}/predict`, {
    file: http.file(image, "forged.jpg", "image/jpeg"),
  });
  check(res, {
    "status is 200": (r) => r.status === 200,
    // Counts only wrong labels; the status check counts failed requests
    "label is forged": (r) => r.status !== 200 || r.json("label") === "forged",
  });
}
