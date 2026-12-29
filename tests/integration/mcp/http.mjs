// The test server's streamable HTTP app on a free loopback port, which is printed first.
// It exits when its stdin closes, so it cannot outlive the test run.
import { createApp } from "./node_modules/@modelcontextprotocol/server-everything/dist/transports/streamableHttp.js";

console.log = console.error; // the app logs every request
const server = createApp().app.listen(0, "127.0.0.1", () => {
  process.stdout.write(`${server.address().port}\n`);
});
process.stdin.on("end", () => process.exit(0)).resume();
