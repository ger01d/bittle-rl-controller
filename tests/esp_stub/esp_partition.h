#pragma once
#include "Arduino.h"
typedef enum { ESP_PARTITION_TYPE_DATA = 1 } esp_partition_type_t;
typedef int esp_partition_subtype_t;
typedef enum { SPI_FLASH_MMAP_DATA } spi_flash_mmap_memory_t;
typedef uint32_t spi_flash_mmap_handle_t;
struct esp_partition_t { size_t size; };
inline const esp_partition_t *esp_partition_find_first(esp_partition_type_t, esp_partition_subtype_t st, const char *n) {
  static esp_partition_t p{stub.flash.size()};
  return stub.havePartition && st == 0x40 && !strcmp(n, "policy") ? &p : nullptr;
}
inline esp_err_t esp_partition_erase_range(const esp_partition_t *p, size_t off, size_t n) {
  if (off % 4096 || n % 4096 || off + n > p->size) return 1;
  memset(&stub.flash[off], 0xFF, n); return ESP_OK;
}
inline esp_err_t esp_partition_write(const esp_partition_t *p, size_t off, const void *b, size_t n) {
  if (off + n > p->size) return 1;
  for (size_t i = 0; i < n; i++) stub.flash[off + i] &= ((const uint8_t *)b)[i];
  return ESP_OK;
}
inline esp_err_t esp_partition_mmap(const esp_partition_t *p, size_t off, size_t n, spi_flash_mmap_memory_t, const void **out,
                                    spi_flash_mmap_handle_t *h) {
  if (off + n > p->size) return 1;
  *out = &stub.flash[off]; *h = 1 + (uint32_t)off; stub.maps++; return ESP_OK;
}
inline void spi_flash_munmap(spi_flash_mmap_handle_t) { stub.maps--; }
