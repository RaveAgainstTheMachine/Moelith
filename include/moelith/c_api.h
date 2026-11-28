#ifndef MOELITH_C_API_H
#define MOELITH_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOELITH_VERSION_MAJOR 0
#define MOELITH_VERSION_MINOR 5
#define MOELITH_VERSION_PATCH 0
#define MOELITH_VERSION_STRING "0.5.0"

#define MOELITH_TILE_ALIGNMENT 4096u

typedef enum moelith_status_t {
    MOELITH_OK = 0,
    MOELITH_ERR_INVALID_ARG = 1,
    MOELITH_ERR_IO = 2,
    MOELITH_ERR_FORMAT = 3,
    MOELITH_ERR_CHECKSUM = 4,
    MOELITH_ERR_OOM = 5,
    MOELITH_ERR_UNSUPPORTED = 6
} moelith_status_t;

typedef enum moelith_tier_t {
    MOELITH_TIER_VRAM = 0,
    MOELITH_TIER_RAM = 1,
    MOELITH_TIER_NVME = 2,
    MOELITH_TIER_MESH = 3
} moelith_tier_t;

typedef enum moelith_slice_kind_t {
    MOELITH_SLICE_BASE = 0,
    MOELITH_SLICE_DELTA = 1,
    MOELITH_SLICE_DENSE = 2,
    MOELITH_SLICE_NGRAM = 3,
    MOELITH_SLICE_VISION = 4
} moelith_slice_kind_t;

typedef struct moelith_tile_id_t {
    uint16_t layer_id;
    uint16_t expert_id;
    uint8_t slice_kind;
    uint8_t reserved[3];
} moelith_tile_id_t;

/* Returns static semantic version string (e.g. "0.0.1"). */
const char *moelith_version_string(void);

#ifdef __cplusplus
}
#endif

#endif /* MOELITH_C_API_H */
