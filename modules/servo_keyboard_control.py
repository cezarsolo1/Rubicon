import serial
import time

PORT = "/dev/cu.usbserial-110"   # your port from the Arduino IDE
BAUD = 115200

class Servo:
    def __init__(self, port=PORT, baud=BAUD):
        self.ser = serial.Serial(port, baud, timeout=0.1)
        time.sleep(2)              # opening the port resets the ESP32, wait for boot
        self.ser.reset_input_buffer()

    def send(self, cmd):
        self.ser.write((cmd + "\n").encode())
        time.sleep(0.02)
        while self.ser.in_waiting:
            print("ESP32:", self.ser.readline().decode(errors="ignore").strip())

    def angle(self, deg):  self.send(f"a{deg}")
    def pulse(self, us):   self.send(f"u{us}")
    def up(self):          self.send("+")
    def down(self):        self.send("-")
    def step(self, us):    self.send(f"s{us}")

    def close(self):       self.ser.close()


if __name__ == "__main__":
    s = Servo()
    print("Type: + / - / a90 / u1600 / s10 / q to quit")
    try:
        while True:
            cmd = input("> ").strip()
            if cmd == "q":
                break
            if cmd:
                s.send(cmd)
    finally:
        s.close()