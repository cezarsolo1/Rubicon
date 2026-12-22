const int SERVO_PIN = 13;
const int LED_PIN = 2;

const int US_MIN = 500;
const int US_MAX = 2500;
int STEP = 50;            // us per + / - press (about 4.5 deg on a 180 deg servo)

int currentUs = 1500;     // start at center

void writeUs(int us) {
  us = constrain(us, US_MIN, US_MAX);
  currentUs = us;
  ledcWrite(SERVO_PIN, (uint32_t)us * 16383 / 20000);
  Serial.printf("Pulse: %d us  (~%d deg)\n", us, map(us, US_MIN, US_MAX, 0, 180));
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  ledcAttach(SERVO_PIN, 50, 14);
  writeUs(currentUs);
  Serial.println("Commands: + / -  step | a<deg> angle | u<us> pulse | s<step> step size");
}

void loop() {
  if (!Serial.available()) return;

  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  if (cmd.length() == 0) return;

  char c = cmd.charAt(0);
  int val = cmd.substring(1).toInt();

  switch (c) {
    case '+': writeUs(currentUs + STEP); break;
    case '-': writeUs(currentUs - STEP); break;
    case 'a': writeUs(map(val, 0, 180, US_MIN, US_MAX)); break;
    case 'u': writeUs(val); break;
    case 's': STEP = val; Serial.printf("Step: %d us\n", STEP); break;
    default:  Serial.println("Unknown command");
  }
  digitalWrite(LED_PIN, !digitalRead(LED_PIN));
}