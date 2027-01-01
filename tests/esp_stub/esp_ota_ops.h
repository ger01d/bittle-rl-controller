#pragma once
#include "Arduino.h"
struct esp_app_desc_t { uint8_t app_elf_sha256[32]; };
inline const esp_app_desc_t *esp_ota_get_app_description() { static esp_app_desc_t d; memcpy(d.app_elf_sha256, &stub.build, 4); return &d; }
