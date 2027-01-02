// A WebSocket of the gateway: connects, reconnects with a growing pause, and stays closed when the user or the gateway says so.

const FIRST_PAUSE_MS = 500;
const LONGEST_PAUSE_MS = 8000;
// The gateway's code for a desktop session that another page already uses.
const OTHER_PAGE_IN_USE = 4001;

export class Connection {
  constructor(url, onEvent, onState) {
    this.url = url;
    this.onEvent = onEvent;
    this.onState = onState;
    this.socket = null;
    this.timer = null;
    this.pauseMs = FIRST_PAUSE_MS;
  }

  get online() { return this.socket?.readyState === 1; }

  connect() {
    this.disconnect();
    this.pauseMs = FIRST_PAUSE_MS;
    this.open();
  }

  open() {
    this.onState("connecting");
    const socket = new WebSocket(this.url);
    this.socket = socket;
    socket.onopen = () => {
      this.pauseMs = FIRST_PAUSE_MS;
      this.onState("online");
    };
    // Only the screen socket carries pictures, as binary messages.
    socket.onmessage = ({ data }) => this.onEvent(typeof data === "string" ? JSON.parse(data) : data);
    socket.onclose = (event) => {
      if (socket !== this.socket) return;
      this.socket = null;
      if (event.code === OTHER_PAGE_IN_USE) return this.onState("in use");
      this.onState("lost");
      this.timer = setTimeout(() => this.open(), this.pauseMs);
      this.pauseMs = Math.min(this.pauseMs * 2, LONGEST_PAUSE_MS);
    };
  }

  disconnect() {
    clearTimeout(this.timer);
    const socket = this.socket;
    this.socket = null;
    socket?.close();
    this.onState("offline");
  }

  send(message) {
    if (!this.online) return false;
    this.socket.send(message instanceof ArrayBuffer ? message : JSON.stringify(message));
    return true;
  }
}
