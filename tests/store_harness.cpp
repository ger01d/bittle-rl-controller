// Runs firmware/*/policy_store.h on the host against a simulated flash (tests/esp_stub).
//   store_harness <policy_a.bin> <policy_b.bin> <big.bin>     prints "OK <checks>" or the failed check
#include <fstream>
#include <iterator>
#include "Arduino.h"
#include "../firmware/bittle_rl_dualshock/policy_store.h"

static int checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); return 1; } } while (0)
static std::string slurp(const char *p) { std::ifstream f(p, std::ios::binary); return {std::istreambuf_iterator<char>(f), {}}; }

// What the `U` command does, seen from the serial port. Returns the robot's answers.
static std::string upload(PolicyStore &st, PolicyCfg &pol, const std::string &file, size_t announced, uint32_t crc, bool &ok) {
  Stream port; port.in = file;
  ok = false;
  const char *e = st.beginWrite(announced);
  if (e) return e;
  if (!receiveUpload(port, announced, crc, [&](const uint8_t *d, size_t n, size_t) { return st.write(d, n); })) return port.out;
  e = st.finish(pol);
  ok = !e;
  return e ? e : port.out;
}
static uint32_t crcOf(const std::string &s) { return crc32Update(0, (const uint8_t *)s.data(), s.size()); }
static std::string up(PolicyStore &st, PolicyCfg &pol, const std::string &f, bool &ok) { return upload(st, pol, f, f.size(), crcOf(f), ok); }

int main(int, char **v) {
  std::string A = slurp(v[1]), B = slurp(v[2]), big = slurp(v[3]);
  bool small = A.size() < 32768;                                             // does the first policy fit into RAM?
  PolicyCfg builtin = {}; strcpy(builtin.name, "builtin");
  bool ok;
  PolicyStore s; PolicyCfg pol = builtin;
  CHECK(s.begin(pol) && !strcmp(pol.name, "builtin"));                       // nothing uploaded yet
  std::string r = up(s, pol, A, ok);
  CHECK(ok && !strcmp(pol.name, "policy_a") && pol.fromFlash);
  CHECK(r.rfind("READY 256\n", 0) == 0 && r.find("OK " + std::to_string(A.size()) + "\n") != std::string::npos);
  { PolicyStore t; PolicyCfg p = builtin; CHECK(!t.begin(p) && !strcmp(p.name, "policy_a")); stub.maps--; }  // after a reboot
  up(s, pol, B, ok); CHECK(ok && !strcmp(pol.name, "policy_b"));             // the other slot
  up(s, pol, big, ok); CHECK(ok && !strcmp(pol.name, "big"));                // larger than the old 68 kB limit
  up(s, pol, A, ok); CHECK(ok && !strcmp(pol.name, "policy_a"));             // over old data: needs the erase
  CHECK(stub.maps == 1);                                                     // no mapping leaks

  // Nothing of this may cost the active policy, neither now nor after a reboot.
  std::string bad = B; bad[bad.size() / 2] ^= 1;
  up(s, pol, bad, ok); CHECK(!ok && !strcmp(pol.name, "policy_a"));          // broken file: its own CRC
  r = upload(s, pol, B, B.size(), 123, ok); CHECK(!ok && r.find("ERR crc") != std::string::npos);
  r = upload(s, pol, B.substr(0, 9000), B.size(), crcOf(B), ok); CHECK(!ok && r.find("ERR timeout") != std::string::npos);   // link lost
  { // A transfer that stops with an error leaves nothing behind that could be read as a command.
    Stream port; port.in = B; port.in[port.in.size() - 1] = 'G';
    CHECK(!receiveUpload(port, B.size(), crcOf(B), [](const uint8_t *, size_t, size_t t) { return t > 2000 ? "write failed" : nullptr; }));
    CHECK(port.available() == 0 && port.out.find("ERR write failed") != std::string::npos);
  }
  std::string wrong = B;                                                     // valid CRC, but the network computes something else
  float w = 3.f; memcpy(&wrong[wrong.size() - 8], &w, 4);
  uint32_t c = crc32Update(0, (const uint8_t *)wrong.data(), wrong.size() - 4); memcpy(&wrong[wrong.size() - 4], &c, 4);
  r = up(s, pol, wrong, ok); CHECK(!ok && r == "self-test failed");
  r = up(s, pol, std::string(200000, 'x'), ok); CHECK(!ok && r.find("larger") != std::string::npos);
  r = up(s, pol, std::string(5000, 'x'), ok); CHECK(!ok);
  stub.nvsBroken = true; up(s, pol, B, ok); CHECK(!ok && !strcmp(pol.name, "policy_a")); stub.nvsBroken = false;
  CHECK(stub.maps == 1);
  for (int k = 0; k < pol.nTest; k++) {                                      // it still computes
    float act[PC_NOUT]; mlpForward(pol, pol.testObs + k * PC_OBS, act);
    for (int i = 0; i < PC_NOUT; i++) CHECK(fabsf(act[i] - pol.testAct[k * PC_NOUT + i]) < 1e-4f);
  }
  { PolicyStore t; PolicyCfg p = builtin; CHECK(!t.begin(p) && !strcmp(p.name, "policy_a")); stub.maps--; }

  // Weights in RAM: same results; too large or too little memory: they stay in the flash.
  {
    PolicyRam ram; PolicyCfg flash = pol;
    CHECK(ram.load(pol) == small && ram.used() == small && (pol.W[0] != flash.W[0]) == small);
    for (int again = 0; again < 2; again++) {                                // also when it is loaded a second time
      for (int k = 0; k < pol.nLayers; k++) {
        CHECK(!memcmp(pol.W[k], flash.W[k], sizeof(float) * pol.layerIn[k] * pol.layerOut[k]));
        CHECK(!memcmp(pol.B[k], flash.B[k], sizeof(float) * pol.layerOut[k]));
      }
      pol = flash; CHECK(ram.load(pol) == small);
    }
    stub.freeHeap = 50000; pol = flash; CHECK(!ram.load(pol) && pol.W[0] == flash.W[0]); stub.freeHeap = 120000;
    up(s, pol, big, ok); CHECK(ok); const float *w = pol.W[0]; CHECK(!ram.load(pol) && !ram.used() && pol.W[0] == w);
    up(s, pol, A, ok); CHECK(ok && ram.load(pol) == small);
    pol = builtin; CHECK(!small || ram.used());
  }

  // A new firmware build uses its own compiled-in policy; so does `R`.
  stub.build++; { PolicyStore t; PolicyCfg p = builtin; CHECK(t.begin(p) && !strcmp(p.name, "builtin")); } stub.build--;
  pol = builtin; s.forget(); CHECK(stub.maps == 0);
  { PolicyStore t; PolicyCfg p = builtin; CHECK(t.begin(p) && !strcmp(p.name, "builtin")); }
  up(s, pol, B, ok); CHECK(ok && !strcmp(pol.name, "policy_b"));
  stub.havePartition = false;                                                // old partition table: a clear message, no crash
  { PolicyStore t; PolicyCfg p = builtin; CHECK(t.begin(p) && t.beginWrite(100) && t.write((const uint8_t *)"x", 1)); }
  printf("OK %d\n", checks);
}
