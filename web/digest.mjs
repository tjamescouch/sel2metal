// A short fingerprint of a run's numbers, the same in Node and in a page:
// the first 16 hex digits of the SHA-256 of every result's float64 bytes.
export async function digest(arrays) {
  let n = 0;
  for (const a of arrays) n += a.byteLength;
  const all = new Uint8Array(n);
  let at = 0;
  for (const a of arrays) {
    all.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), at);
    at += a.byteLength;
  }
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", all));
  return [...hash.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
