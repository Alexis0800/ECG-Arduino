const uint8_t PIN_EMG = A0;
const uint32_t T_MUESTRA_US = 1000UL; // 1 ms = 1 kHz
uint32_t t_next = 0;

void setup() {
    Serial.begin(115200);
    analogReference(DEFAULT);
    pinMode(PIN_EMG, INPUT);
    Serial.println(F("t_ms,emg_raw"));
}

void loop() {
    uint32_t now_us = micros();
    if (now_us - t_next >= T_MUESTRA_US) {
        t_next = now_us;
        uint16_t v = analogRead(PIN_EMG);
        Serial.print(millis());
        Serial.print(',');
        Serial.println(v);
    }
}