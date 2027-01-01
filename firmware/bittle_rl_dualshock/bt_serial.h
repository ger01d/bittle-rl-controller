// Bluetooth serial port (SPP) next to the gamepad: Bluepad32 brings BTstack, and BTstack can do both at once.
// Same device name, channel and commands as the developer firmware, so tools/robot.py --bt works with both.
//
// Bluepad32 takes every incoming connection for a gamepad and drops it after 20 s if it is none. A computer or
// phone is therefore taken off its device list right after connecting (forgetDevice).
//
// Threads: everything named on... runs in the BTstack task, the Stream functions in loop(). They share only the two
// stream buffers (one writer, one reader each) and the flags below; loop() reaches BTstack through
// btstack_run_loop_execute_on_main_thread.
#pragma once
#include <Arduino.h>
#include <freertos/stream_buffer.h>
extern "C" {
#include <btstack.h>
#include <uni_hid_device.h>
}

class BtSerial : public Stream {
 public:
  // After BP32.setup(). `name` must stay valid.
  void begin(const char *name) {
    self = this;
    devName = name;
    rx = xStreamBufferCreate(RX_BYTES, 1);
    tx = xStreamBufferCreate(TX_BYTES, 1);
    if (!rx || !tx) { Serial.println("Bluetooth serial: out of memory"); return; }
    startReg.callback = onStart; sendReg.callback = onWantSend; creditReg.callback = onWantCredits; visReg.callback = onVisible;
    btstack_run_loop_execute_on_main_thread(&startReg);
  }
  bool connected() const { return cid != 0; }
  // Visible for pairing. A paired computer can connect either way.
  void setVisible(bool on) { visible = on; if (tx) btstack_run_loop_execute_on_main_thread(&visReg); }
  // While walking: drop output instead of waiting, the control loop must not stall.
  bool realtime = false;

  int available() override { return rx ? (int)xStreamBufferBytesAvailable(rx) + (peeked >= 0) : 0; }
  int peek() override { if (peeked < 0) peeked = take(); return peeked; }
  int read() override {
    if (peeked >= 0) { int c = peeked; peeked = -1; return c; }
    return take();
  }
  size_t write(uint8_t c) override { return write(&c, 1); }
  size_t write(const uint8_t *buf, size_t n) override {
    if (!connected() || !tx) return n;                      // nobody listens
    size_t done = 0;
    unsigned long t0 = millis();
    while (done < n && connected()) {
      done += xStreamBufferSend(tx, buf + done, n - done, 0);
      btstack_run_loop_execute_on_main_thread(&sendReg);
      if (done == n || realtime || millis() - t0 > 500) break;
      delay(2);
    }
    return done;
  }
  using Print::write;
  void flush() override {}

 private:
  static const uint16_t FRAME = 512;                        // largest RFCOMM frame we accept
  static const size_t RX_BYTES = 2048, TX_BYTES = 1024;

  int take() {
    uint8_t c;
    if (!rx || xStreamBufferReceive(rx, &c, 1, 0) != 1) return -1;
    if (starved) btstack_run_loop_execute_on_main_thread(&creditReg);    // the sender waits for room
    return c;
  }

  // ---- BTstack task ----
  static void onStart(void *) {
    BtSerial &s = *self;
    s.hciReg.callback = onHci;
    hci_add_event_handler(&s.hciReg);                       // after Bluepad32's own handler
    rfcomm_init();
    rfcomm_register_service_with_initial_credits(onRfcomm, 1, FRAME, 1);
    memset(s.record, 0, sizeof(s.record));
    spp_create_sdp_record(s.record, sdp_create_service_record_handle(), 1, s.devName);
    sdp_register_service(s.record);
    gap_set_local_name(s.devName);
    gap_discoverable_control(s.visible ? 1 : 0);
  }
  static void onVisible(void *) { gap_discoverable_control(self->visible ? 1 : 0); }
  static void onWantSend(void *) { if (self->cid) rfcomm_request_can_send_now_event(self->cid); }
  static void onWantCredits(void *) { self->grant(); }

  // Never more frames on the way than fit into the receive buffer.
  void grant() {
    if (!cid) return;
    size_t room = xStreamBufferSpacesAvailable(rx);
    uint8_t n = 0;
    while (room >= (size_t)(credits + n + 1) * FRAME) n++;
    if (n) { credits += n; rfcomm_grant_credits(cid, n); }
    starved = credits == 0;
  }

  static void forgetDevice(bd_addr_t addr) {
    uni_hid_device_t *d = uni_hid_device_get_instance_for_address(addr);
    if (d) uni_hid_device_delete(d);                        // also removes its 20 s timer; the link stays up
  }

  static void onHci(uint8_t type, uint16_t, uint8_t *p, uint16_t) {
    if (type != HCI_EVENT_PACKET) return;
    BtSerial &s = *self;
    bd_addr_t a;
    if (hci_event_packet_get_type(p) == HCI_EVENT_CONNECTION_REQUEST) {
      hci_event_connection_request_get_bd_addr(p, a);
      uint32_t major = (hci_event_connection_request_get_class_of_device(p) >> 8) & 0x1f;
      if (major == 1 || major == 2) { memcpy(s.hostAddr, a, 6); s.hostPending = true; }     // computer or phone
    } else if (hci_event_packet_get_type(p) == HCI_EVENT_CONNECTION_COMPLETE && s.hostPending) {
      hci_event_connection_complete_get_bd_addr(p, a);
      if (memcmp(a, s.hostAddr, 6) == 0) { s.hostPending = false; forgetDevice(a); }
    }
  }

  static void onRfcomm(uint8_t type, uint16_t channel, uint8_t *p, uint16_t size) {
    BtSerial &s = *self;
    if (type == RFCOMM_DATA_PACKET) {
      if (channel != s.cid) return;
      xStreamBufferSend(s.rx, p, size, 0);
      if (s.credits) s.credits--;
      s.grant();
      return;
    }
    if (type != HCI_EVENT_PACKET) return;
    switch (hci_event_packet_get_type(p)) {
      case RFCOMM_EVENT_INCOMING_CONNECTION: {
        uint16_t c = rfcomm_event_incoming_connection_get_rfcomm_cid(p);
        if (s.cid || s.pendingCid) rfcomm_decline_connection(c);           // one computer at a time
        else { s.pendingCid = c; rfcomm_accept_connection(c); }
        break;
      }
      case RFCOMM_EVENT_CHANNEL_OPENED: {
        s.pendingCid = 0;
        if (rfcomm_event_channel_opened_get_status(p)) break;
        bd_addr_t a;
        rfcomm_event_channel_opened_get_bd_addr(p, a);
        forgetDevice(a);                                    // whatever class it announced: it speaks serial, no gamepad
        s.mtu = rfcomm_event_channel_opened_get_max_frame_size(p);
        while (xStreamBufferReceive(s.tx, s.out, sizeof(s.out), 0)) {}     // leftovers of the last connection
        s.credits = 1;
        s.cid = rfcomm_event_channel_opened_get_rfcomm_cid(p);
        s.grant();
        break;
      }
      case RFCOMM_EVENT_CAN_SEND_NOW: {
        if (!s.cid) break;
        size_t n = xStreamBufferReceive(s.tx, s.out, s.mtu < sizeof(s.out) ? s.mtu : sizeof(s.out), 0);
        if (n) rfcomm_send(s.cid, s.out, n);
        if (!xStreamBufferIsEmpty(s.tx)) rfcomm_request_can_send_now_event(s.cid);
        break;
      }
      case RFCOMM_EVENT_CHANNEL_CLOSED:
        if (rfcomm_event_channel_closed_get_rfcomm_cid(p) == s.cid) { s.cid = 0; s.starved = false; }
        s.pendingCid = 0;
        break;
    }
  }

  static BtSerial *self;
  const char *devName = nullptr;
  StreamBufferHandle_t rx = nullptr, tx = nullptr;
  volatile uint16_t cid = 0;                                // 0 = no connection
  volatile bool visible = true, starved = false;
  uint16_t pendingCid = 0, mtu = 0;
  size_t credits = 0;
  int peeked = -1;
  bool hostPending = false;
  bd_addr_t hostAddr = {0};
  uint8_t record[160], out[256];
  btstack_context_callback_registration_t startReg = {}, sendReg = {}, creditReg = {}, visReg = {};
  btstack_packet_callback_registration_t hciReg = {};
};
BtSerial *BtSerial::self = nullptr;
