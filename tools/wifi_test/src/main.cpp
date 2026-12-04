// Wi-Fi link test: connect, answer ping, report. See platformio.ini.
// Build flags add the camera firmware's hardware pieces one at a time:
//   WIFI_TEST_CPU160  CPU at 160 MHz, as the firmware sets it
//   WIFI_TEST_SD      SD card mounted (1-bit SDMMC), as for config storage
//   WIFI_TEST_LED     RGB status LED written once a second
//   WIFI_TEST_CAMERA  OV5640 running as in motion mode: 20 MHz XCLK, VGA JPEG,
//                     one PSRAM frame buffer, a frame grabbed every 200 ms
//   WIFI_TEST_XCLK_HZ=<hz>  camera clock instead of 20 MHz
//   WIFI_TEST_FB_DRAM       frame buffer in internal RAM instead of PSRAM
//   WIFI_TEST_TOGGLE_S=<s>  camera on for <s> seconds, then fully stopped
//                           (esp_camera_deinit: no XCLK, no DMA) for <s>, repeating
//   WIFI_TEST_STANDBY       when stopping, first put the OV5640 into software standby
//                           (register 0x3008 = 0x42) so it stops driving its outputs
//                           even if something still clocks it
//   WIFI_TEST_XCLK_OFF      after stopping, disconnect the XCLK pin. On the ESP32-S3
//                           esp_camera_deinit() leaves XCLK running: the LCD_CAM
//                           peripheral generates it and the driver never turns it off
#include <Arduino.h>
#include <WiFi.h>
#include <esp_wifi.h>

#include "secrets.h"

#if defined(WIFI_TEST_SD)
#include <SD_MMC.h>
#endif
#if defined(WIFI_TEST_CAMERA) || defined(WIFI_TEST_SD) || defined(WIFI_TEST_LED)
#include "board_pins.h"
#endif
#if defined(WIFI_TEST_CAMERA)
#include <driver/gpio.h>
#include <driver/periph_ctrl.h>
#include <esp_camera.h>
#endif

namespace {

unsigned long lastReportMs = 0;
[[maybe_unused]] unsigned long lastLedMs = 0;
uint32_t framesGrabbed = 0;
uint32_t frameFailures = 0;

#if defined(WIFI_TEST_CAMERA)
bool startCamera() {
  camera_config_t config = {};
  config.pin_pwdn = kCamPwdnPin;
  config.pin_reset = kCamResetPin;
  config.pin_xclk = kCamXclkPin;
  config.pin_sccb_sda = kCamSiodPin;
  config.pin_sccb_scl = kCamSiocPin;
  config.pin_d7 = kCamY9Pin;
  config.pin_d6 = kCamY8Pin;
  config.pin_d5 = kCamY7Pin;
  config.pin_d4 = kCamY6Pin;
  config.pin_d3 = kCamY5Pin;
  config.pin_d2 = kCamY4Pin;
  config.pin_d1 = kCamY3Pin;
  config.pin_d0 = kCamY2Pin;
  config.pin_vsync = kCamVsyncPin;
  config.pin_href = kCamHrefPin;
  config.pin_pclk = kCamPclkPin;
#if defined(WIFI_TEST_XCLK_HZ)
  config.xclk_freq_hz = WIFI_TEST_XCLK_HZ;
#else
  config.xclk_freq_hz = 20000000;
#endif
  config.ledc_timer = LEDC_TIMER_0;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_VGA;
  config.jpeg_quality = 10;
  config.fb_count = 1;
#if defined(WIFI_TEST_FB_DRAM)
  config.fb_location = CAMERA_FB_IN_DRAM;
#else
  config.fb_location = CAMERA_FB_IN_PSRAM;
#endif
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  const esp_err_t result = esp_camera_init(&config);
  Serial.printf("Camera init: %s (xclk %d Hz, frame buffer in %s)\n",
                result == ESP_OK ? "ok" : esp_err_to_name(result), config.xclk_freq_hz,
                config.fb_location == CAMERA_FB_IN_DRAM ? "internal RAM" : "PSRAM");
  return result == ESP_OK;
}

volatile bool cameraRunning = false;

// Like the firmware's motion task: core 1, priority 1, a frame every 200 ms.
void cameraTask(void *) {
#if defined(WIFI_TEST_TOGGLE_S)
  unsigned long phaseStartedMs = millis();
#endif
  while (true) {
#if defined(WIFI_TEST_TOGGLE_S)
    if (millis() - phaseStartedMs >= WIFI_TEST_TOGGLE_S * 1000UL) {
      phaseStartedMs = millis();
      if (cameraRunning) {
#if defined(WIFI_TEST_STANDBY)
        sensor_t *sensor = esp_camera_sensor_get();
        const int written = sensor != nullptr ? sensor->set_reg(sensor, 0x3008, 0xff, 0x42) : -1;
        Serial.printf("[%lu s] OV5640 standby write: %s\n", millis() / 1000,
                      written == 0 ? "ok" : "failed");
        delay(50);
#endif
        esp_camera_deinit();
#if defined(WIFI_TEST_XCLK_OFF)
        gpio_reset_pin(static_cast<gpio_num_t>(kCamXclkPin));
        Serial.printf("[%lu s] XCLK pin %d disconnected\n", millis() / 1000, kCamXclkPin);
#endif
        cameraRunning = false;
        Serial.printf("[%lu s] >>> camera STOPPED\n", millis() / 1000);
      } else {
        cameraRunning = startCamera();
        Serial.printf("[%lu s] >>> camera RUNNING\n", millis() / 1000);
      }
    }
    if (!cameraRunning) {
      vTaskDelay(pdMS_TO_TICKS(200));
      continue;
    }
#endif
    camera_fb_t *frame = esp_camera_fb_get();
    if (frame != nullptr) {
      ++framesGrabbed;
      esp_camera_fb_return(frame);
    } else {
      ++frameFailures;
    }
    vTaskDelay(pdMS_TO_TICKS(200));
  }
}
#endif
uint32_t disconnects = 0;
bool wasConnected = false;

void printLink() {
  wifi_ap_record_t ap = {};
  const bool haveAp = esp_wifi_sta_get_ap_info(&ap) == ESP_OK;
  int8_t txQuarterDbm = 0;
  esp_wifi_get_max_tx_power(&txQuarterDbm);
  Serial.printf("[%lu s] %s ip %s rssi %d dBm ch %d bssid %s tx %.1f dBm sleep %s "
                "disconnects %lu heap %u frames %lu (failed %lu)%s\n",
                millis() / 1000, WiFi.status() == WL_CONNECTED ? "connected" : "DOWN",
                WiFi.localIP().toString().c_str(), WiFi.RSSI(), WiFi.channel(),
                haveAp ? WiFi.BSSIDstr().c_str() : "-", txQuarterDbm / 4.0f,
                WiFi.getSleep() ? "on" : "off", static_cast<unsigned long>(disconnects),
                ESP.getFreeHeap(), static_cast<unsigned long>(framesGrabbed),
                static_cast<unsigned long>(frameFailures),
#if defined(WIFI_TEST_CAMERA)
                cameraRunning ? " camera on" : " camera off");
#else
                "");
#endif
}

}  // namespace

void setup() {
#if defined(WIFI_TEST_CAMERA)
  periph_module_reset(PERIPH_LCD_CAM_MODULE);  // as the firmware does at boot
  periph_module_reset(PERIPH_GDMA_MODULE);
  periph_module_reset(PERIPH_LEDC_MODULE);
#endif
#if defined(WIFI_TEST_LED)
  neopixelWrite(kRgbLedPin, 0, 0, 0);
#endif
#if defined(WIFI_TEST_CPU160)
  setCpuFrequencyMhz(160);
#endif
  Serial.begin(115200);
  delay(500);
  Serial.println("\nWi-Fi test");
  Serial.printf("  cpu %lu MHz, sd %s, led %s, camera %s\n",
                static_cast<unsigned long>(getCpuFrequencyMhz()),
#if defined(WIFI_TEST_SD)
                "on",
#else
                "off",
#endif
#if defined(WIFI_TEST_LED)
                "on",
#else
                "off",
#endif
#if defined(WIFI_TEST_CAMERA)
                "on");
#else
                "off");
#endif
#if defined(WIFI_TEST_SD)
  SD_MMC.setPins(kSdClkPin, kSdCmdPin, kSdD0Pin);
  Serial.printf("SD mount: %s\n", SD_MMC.begin("/sdcard", true) ? "ok" : "failed");
#endif
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.persistent(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
#ifdef WIFI_TEST_TX_15DBM
  WiFi.setTxPower(WIFI_POWER_15dBm);
  Serial.println("Transmit power capped at 15 dBm (as in the camera firmware)");
#else
  Serial.println("Transmit power at the default maximum");
#endif
  const unsigned long started = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - started < 20000) delay(100);
#if defined(WIFI_TEST_CAMERA)
  cameraRunning = startCamera();
  if (cameraRunning) xTaskCreatePinnedToCore(cameraTask, "camera", 4096, nullptr, 1, nullptr, 1);
#endif
  printLink();
}

void loop() {
  const bool connected = WiFi.status() == WL_CONNECTED;
  if (wasConnected && !connected) {
    ++disconnects;
    Serial.printf("[%lu s] Wi-Fi dropped (status %d)\n", millis() / 1000,
                  static_cast<int>(WiFi.status()));
  }
  wasConnected = connected;
#if defined(WIFI_TEST_LED)
  if (millis() - lastLedMs >= 1000) {
    lastLedMs = millis();
    static bool on = false;
    on = !on;
    neopixelWrite(kRgbLedPin, 0, on ? 8 : 0, 0);
  }
#endif
  if (millis() - lastReportMs >= 5000) {
    lastReportMs = millis();
    printLink();
  }
  delay(50);
}
