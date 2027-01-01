// Uploaded policies: received over USB or Bluetooth, stored in the flash partition "policy" (partitions.csv).
// Any policy up to 128 kB fits and runs from the memory-mapped flash, like the compiled-in one; the weights of a small
// network are copied to RAM (PolicyRam). Two slots: a new policy goes into the free one and becomes active only after its CRC and its
// self-test passed, so a broken upload never costs the policy that works.
// A new firmware build starts with its compiled-in policy again (the choice is tied to the build).
// Identical in both sketches; tests/store_harness.cpp runs it on the host against a simulated flash.
#pragma once
#include <esp_ota_ops.h>
#include <esp_partition.h>
#include "policy_core.h"

#define POLICY_SLOT_BYTES 0x20000u        // 128 kB, two slots
#define POLICY_SECTOR 4096u
#define POLICY_RAM_MAX 32768u             // larger networks stay in the flash
#define POLICY_RAM_RESERVE 40960u         // heap that must stay free for Bluetooth and the rest

// Weights in RAM: the network does not wait for the flash and its 32 kB cache. Call load() after every change of `pol`.
class PolicyRam {
 public:
  ~PolicyRam() { free(buf); }
  // Copies the weights and lets `pol` use the copy. False: too large or not enough memory, `pol` keeps reading the flash
  // (same results, only slower).
  bool load(PolicyCfg &pol) {
    free(buf); buf = nullptr;             // `pol` has just been set and points to the flash
    size_t bytes = 0;
    for (int k = 0; k < pol.nLayers; k++) bytes += (size_t)(pol.layerIn[k] + 1) * pol.layerOut[k] * sizeof(float);
    if (bytes > POLICY_RAM_MAX || ESP.getFreeHeap() < bytes + POLICY_RAM_RESERVE) return false;
    buf = (float *)malloc(bytes);
    if (!buf) return false;
    float *to = buf;
    for (int k = 0; k < pol.nLayers; k++) {
      size_t nW = (size_t)pol.layerIn[k] * pol.layerOut[k], nB = pol.layerOut[k];
      memcpy(to, pol.W[k], nW * sizeof(float)); pol.W[k] = to; to += nW;
      memcpy(to, pol.B[k], nB * sizeof(float)); pol.B[k] = to; to += nB;
    }
    return true;
  }
  bool used() const { return buf != nullptr; }

 private:
  float *buf = nullptr;
};

class PolicyStore {
 public:
  // Boot: finds the partition and loads the active policy. nullptr = loaded, else why not.
  const char *begin(PolicyCfg &pol) {
    part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "policy");
    if (!part || part->size < 2 * POLICY_SLOT_BYTES) { part = nullptr; return "no policy partition (flash over USB once)"; }
    Active a;
    if (!readActive(a)) return "none uploaded";
    PolicyCfg cand;
    const void *p; spi_flash_mmap_handle_t h;
    const char *err = open(a.slot, a.len, cand, p, h);
    if (err) return err;
    handle = h; mapped = true; slot = a.slot; pol = cand;
    return nullptr;
  }

  const char *beginWrite(size_t size) {
    if (!part) return "no policy partition (flash over USB once)";
    if (size > POLICY_SLOT_BYTES) return "policy larger than 128 kB";
    wSlot = slot == 0 ? 1 : 0;
    wLen = size; wPos = 0; wErased = 0;
    return nullptr;
  }

  const char *write(const uint8_t *buf, size_t n) {
    if (!part || wPos + n > wLen) return "more data than announced";
    while (wErased < wPos + n) {          // sector by sector, so no long pause for Bluetooth
      if (esp_partition_erase_range(part, wSlot * POLICY_SLOT_BYTES + wErased, POLICY_SECTOR) != ESP_OK) return "flash erase failed";
      wErased += POLICY_SECTOR;
    }
    if (esp_partition_write(part, wSlot * POLICY_SLOT_BYTES + wPos, buf, n) != ESP_OK) return "flash write failed";
    wPos += n;
    return nullptr;
  }

  // Checks the uploaded policy in the flash and makes it active. On any error `pol` stays as it is.
  const char *finish(PolicyCfg &pol) {
    if (wPos != wLen) return "incomplete";
    PolicyCfg cand;
    const void *p; spi_flash_mmap_handle_t h;
    const char *err = open(wSlot, wLen, cand, p, h);
    if (err) return err;
    Active a = {(uint32_t)wSlot, (uint32_t)wLen, buildId()};
    if (!writeActive(a)) { spi_flash_munmap(h); return "cannot save the choice (NVS)"; }
    spi_flash_mmap_handle_t old = handle; bool hadOld = mapped;
    pol = cand; handle = h; mapped = true; slot = wSlot;
    if (hadOld) spi_flash_munmap(old);    // after the switch: nothing points there any more
    return nullptr;
  }

  // Back to the compiled-in policy: call after `pol` points to it again.
  void forget() {
    Preferences nv;
    if (nv.begin("policystore", false)) { nv.remove("active"); nv.end(); }
    if (mapped) spi_flash_munmap(handle);
    mapped = false; slot = -1;
  }

 private:
  struct Active { uint32_t slot, len, build; };

  static uint32_t buildId() {
    uint32_t id;
    memcpy(&id, esp_ota_get_app_description()->app_elf_sha256, 4);
    return id;
  }
  static bool readActive(Active &a) {
    Preferences nv;
    if (!nv.begin("policystore", true)) return false;
    bool ok = nv.getBytesLength("active") == sizeof(a) && nv.getBytes("active", &a, sizeof(a)) == sizeof(a);
    nv.end();
    return ok && a.slot < 2 && a.len <= POLICY_SLOT_BYTES && a.build == buildId();
  }
  static bool writeActive(const Active &a) {   // one NVS entry: the switch is all or nothing
    Preferences nv;
    if (!nv.begin("policystore", false)) return false;
    bool ok = nv.putBytes("active", &a, sizeof(a)) == sizeof(a);
    nv.end();
    return ok;
  }

  // Maps a slot, parses it (CRC, format, sizes) and runs its self-test.
  const char *open(uint32_t s, size_t len, PolicyCfg &out, const void *&p, spi_flash_mmap_handle_t &h) {
    if (esp_partition_mmap(part, s * POLICY_SLOT_BYTES, POLICY_SLOT_BYTES, SPI_FLASH_MMAP_DATA, &p, &h) != ESP_OK)
      return "cannot map the flash";
    const char *err = parsePolicyBlob((const uint8_t *)p, len, out);
    if (!err && out.nTest < 1) err = "no self-test in the file";
    for (int k = 0; !err && k < out.nTest; k++) {
      float act[PC_NOUT];
      mlpForward(out, out.testObs + k * PC_OBS, act);
      for (int i = 0; i < PC_NOUT; i++)
        if (!(fabsf(act[i] - out.testAct[k * PC_NOUT + i]) < 1e-4f)) err = "self-test failed";
    }
    if (err) spi_flash_munmap(h);
    return err;
  }

  const esp_partition_t *part = nullptr;
  spi_flash_mmap_handle_t handle = 0;
  bool mapped = false;
  int slot = -1, wSlot = 0;                 // -1: compiled-in
  size_t wLen = 0, wPos = 0, wErased = 0;
};

// After a broken transfer: drops what is still arriving, or the rest of the file would be read as commands.
inline void dropInput(Stream &port) {
  uint8_t b[32];
  for (unsigned long quiet = millis(); millis() - quiet < 500;) {
    int n = port.available();
    if (n > 0) { port.readBytes(b, n < 32 ? n : 32); quiet = millis(); }
    else delay(1);
  }
}

// The `U <size> <crc32 hex>` transfer: "READY <chunk>", then chunks, each answered with "OK <total>".
// sink(data, n, total) gets every chunk and returns an error text or nullptr. Returns true when all bytes arrived
// and the CRC matches; otherwise the "ERR ..." line has been sent.
template <class Sink>
bool receiveUpload(Stream &port, size_t size, uint32_t crcWanted, Sink sink) {
  static const size_t CHUNK = 256;
  uint8_t buf[CHUNK];
  uint32_t crc = 0;
  size_t total = 0;
  port.printf("READY %u\n", (unsigned)CHUNK);
  while (total < size) {
    size_t want = size - total < CHUNK ? size - total : CHUNK, got = 0;
    unsigned long t0 = millis();
    while (got < want && millis() - t0 < 3000) {
      int n = port.available();
      if (n > 0) got += port.readBytes(buf + got, (size_t)n < want - got ? (size_t)n : want - got);
      else delay(1);
    }
    if (got != want) { dropInput(port); port.printf("ERR timeout at %u\n", (unsigned)total); return false; }
    crc = crc32Update(crc, buf, got);
    const char *err = sink(buf, got, total);
    if (err) { dropInput(port); port.printf("ERR %s\n", err); return false; }
    total += got;
    port.printf("OK %u\n", (unsigned)total);
  }
  if (crc != crcWanted) { port.printf("ERR crc %08lx != %08lx\n", (unsigned long)crc, (unsigned long)crcWanted); return false; }
  return true;
}
