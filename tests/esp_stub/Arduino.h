// Host stand-ins for the few ESP32 / Arduino parts policy_store.h uses: NOR flash (erase whole sectors to 0xFF, a
// write can only clear bits), NVS, a build id and a scripted serial port.
#pragma once
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
typedef int esp_err_t;
#define ESP_OK 0

struct Stub {
  std::vector<uint8_t> flash = std::vector<uint8_t>(0x40000, 0xA5);     // old content, not erased
  std::map<std::string, std::vector<uint8_t>> nvs;
  uint32_t build = 0x11111111;
  bool havePartition = true, nvsBroken = false;
  int maps = 0;
  unsigned long now = 0;
  uint32_t freeHeap = 120000;
};
inline Stub stub;
struct EspClass { uint32_t getFreeHeap() { return stub.freeHeap; } };
inline EspClass ESP;
inline unsigned long millis() { return stub.now; }
inline void delay(unsigned long ms) { stub.now += ms; }

class Preferences {
  std::string ns; bool ro = true;
 public:
  bool begin(const char *n, bool readOnly) { ns = std::string(n) + "/"; ro = readOnly; return !stub.nvsBroken; }
  void end() {}
  size_t getBytesLength(const char *k) { auto i = stub.nvs.find(ns + k); return i == stub.nvs.end() ? 0 : i->second.size(); }
  size_t getBytes(const char *k, void *b, size_t n) { auto &v = stub.nvs[ns + k]; n = std::min(n, v.size()); memcpy(b, v.data(), n); return n; }
  size_t putBytes(const char *k, const void *b, size_t n) { if (ro) return 0; stub.nvs[ns + k].assign((const uint8_t *)b, (const uint8_t *)b + n); return n; }
  bool remove(const char *k) { return stub.nvs.erase(ns + k) > 0; }
};

struct Stream {
  std::string in, out; size_t pos = 0;
  int available() { return (int)(in.size() - pos); }
  size_t readBytes(uint8_t *b, size_t n) { n = std::min(n, in.size() - pos); memcpy(b, in.data() + pos, n); pos += n; return n; }
  void printf(const char *f, ...) { char t[256]; va_list a; va_start(a, f); vsnprintf(t, sizeof t, f, a); va_end(a); out += t; }
};
