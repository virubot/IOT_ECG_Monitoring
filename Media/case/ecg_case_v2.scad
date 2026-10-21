// ================================================================
// Compact IoT ECG Monitor — 3D Printable Enclosure v2 (Parametric)
// Matches reference layout: FRONT shell carries the display/controls/
// logic boards; BACK shell carries the battery + charging + switch.
// Joined with 4 corner M2.5 screws. Units: mm.
// Open in OpenSCAD (free, openscad.org) to tweak and export STL.
//
// *** IMPORTANT ***
// Component footprints below are reasonable estimates for the parts
// you listed (1.3" I2C OLED, AD8232, a compact ESP32-S3 board, a
// 2000mAh LiPo, TP4056, slide switch). Measure your actual boards
// with calipers and adjust the marked variables before printing —
// mounting-hole spacing varies between suppliers even for the "same"
// module.
// ================================================================

// ---- Global case dimensions (matches your reference: 100 x 70 x 30) ----
len_x   = 70;    // external width
len_y   = 100;   // external height
h_front = 14;    // FRONT shell depth (display/electronics side)
h_back  = 16;    // BACK shell depth (battery/charging side)
// total assembled depth = h_front + h_back = 30mm
wall     = 2;    // wall thickness
corner_r = 6;    // outer corner rounding radius
skin     = 1.5;  // floor skin thickness left after hollowing

// ---- Screw bosses (4 corners, self-tapping M2.5) ----
boss_od    = 7;
boss_id    = 2.1;
boss_inset = 9;

// ---- Small mounting posts for PCBs (self-tapping M2) ----
post_od = 5;
post_id = 1.8;
post_h_front = h_front - skin - 1;   // stands up from front-shell inner floor
post_h_back  = h_back - skin - 1;    // stands up from back-shell inner floor

// ================= FRONT SHELL layout (all in mm, origin bottom-left) =====
// OLED 1.3" I2C module  (~35 x 33mm board -> adjust oled_pocket_* to match yours)
oled_center   = [35, 84];
oled_win      = [30, 14];   // visible glass cutout (through-hole)
oled_pocket   = [38, 24];   // recess that seats the PCB from inside
oled_pocket_d = 2;

// AD8232 module (~26 x 24mm) -> mounting posts at diagonal corners
ad8232_post_a = [12, 50];
ad8232_post_b = [30, 70];

// Compact ESP32-S3 board (~25 x 20mm, e.g. "S3 Super Mini" style) -> ADJUST
// if you're using a full-size DevKitC (~52 x 28mm) this case needs to grow.
esp32_post_a  = [46, 50];
esp32_post_b  = [60, 70];

// Buzzer (12mm active buzzer)
buzzer_center = [35, 38];
buzzer_recess_d = 14;
buzzer_recess_depth = 1.5;

// Status LEDs (5mm) — green = power, red = alert
led_green = [22, 20];
led_red   = [48, 20];
led_d     = 5.2;

// Start/Stop button (12mm through-hole for a panel-mount or capped tactile button)
button_center = [35, 10];
button_d      = 12.2;

// Electrode cable exit, left wall of FRONT shell
electrode_slot_y = 60;   // center height on the wall
electrode_slot_w = 8;    // along the wall (y direction)
electrode_slot_h = 4;    // through the wall thickness (z direction)

// ================= BACK SHELL layout =====
// 3.7V 2000mAh LiPo pocket -> ADJUST to your cell's actual size
battery_pos  = [4, 20];    // bottom-left corner of pocket
battery_size = [44, 60];   // width x height
battery_depth = 7;         // recess depth (fits ~6mm cell + tape)

// TP4056 charging module (~26 x 17mm), mounted rotated so its 17mm side
// fits the narrow column beside the battery
tp4056_post_a = [50, 44];
tp4056_post_b = [64, 68];

// Slide power switch — through-cut in the BACK face (toggle pokes outward)
switch_center = [57, 14];
switch_size   = [10, 4];

// USB-C charging port — cut into the bottom edge wall of the BACK shell
usbc_center_x = 57;
usbc_w = 9;
usbc_h = 3.5;

// ================================================================
module rounded_rect(x, y, r, h) {
    hull() {
        for (dx = [r, x - r]) for (dy = [r, y - r])
            translate([dx, dy, 0]) cylinder(r = r, h = h, $fn = 48);
    }
}

module screw_bosses(h, through_hole = true) {
    positions = [
        [boss_inset, boss_inset],
        [len_x - boss_inset, boss_inset],
        [boss_inset, len_y - boss_inset],
        [len_x - boss_inset, len_y - boss_inset]
    ];
    for (p = positions)
        translate([p[0], p[1], 0]) difference() {
            cylinder(d = boss_od, h = h, $fn = 32);
            if (through_hole) translate([0, 0, -1]) cylinder(d = boss_id, h = h + 2, $fn = 24);
        }
}

module mount_post(pos, h) {
    translate([pos[0], pos[1], 0]) difference() {
        cylinder(d = post_od, h = h, $fn = 24);
        translate([0, 0, -1]) cylinder(d = post_id, h = h + 2, $fn = 20);
    }
}

// ---------------- FRONT SHELL ----------------
module case_front() {
    difference() {
        rounded_rect(len_x, len_y, corner_r, h_front);
        // hollow from the inside face down to a thin outer skin
        translate([wall, wall, skin])
            rounded_rect(len_x - 2*wall, len_y - 2*wall, max(corner_r - wall, 1), h_front);
        // OLED viewing window (through-cut)
        translate([oled_center[0] - oled_win[0]/2, oled_center[1] - oled_win[1]/2, -1])
            cube([oled_win[0], oled_win[1], h_front + 2]);
        // LED holes
        translate([led_green[0], led_green[1], -1]) cylinder(d = led_d, h = h_front + 2, $fn = 24);
        translate([led_red[0], led_red[1], -1]) cylinder(d = led_d, h = h_front + 2, $fn = 24);
        // Button hole
        translate([button_center[0], button_center[1], -1]) cylinder(d = button_d, h = h_front + 2, $fn = 32);
        // Buzzer sound vents (3 small holes)
        for (a = [0, 120, 240])
            translate([buzzer_center[0] + 4*cos(a), buzzer_center[1] + 4*sin(a), -1])
                cylinder(d = 1.5, h = h_front + 2, $fn = 12);
        // Electrode cable exit slot, left wall
        translate([-1, electrode_slot_y - electrode_slot_w/2, h_front/2 - electrode_slot_h/2])
            cube([wall + 2, electrode_slot_w, electrode_slot_h]);
        // corner screw clearance holes (through, no threads)
        positions = [
            [boss_inset, boss_inset], [len_x - boss_inset, boss_inset],
            [boss_inset, len_y - boss_inset], [len_x - boss_inset, len_y - boss_inset]
        ];
        for (p = positions)
            translate([p[0], p[1], -1]) cylinder(d = 3, h = h_front + 2, $fn = 24);
    }
    // OLED PCB pocket frame (recess from the inside, doesn't go through)
    translate([oled_center[0] - oled_pocket[0]/2, oled_center[1] - oled_pocket[1]/2, skin])
        difference() {
            cube([oled_pocket[0], oled_pocket[1], oled_pocket_d]);
            translate([wall, wall, -1])
                cube([oled_pocket[0] - 2*wall, oled_pocket[1] - 2*wall, oled_pocket_d + 2]);
        }
    // Buzzer seating recess (shallow raised ring so it doesn't rattle)
    translate([buzzer_center[0], buzzer_center[1], skin])
        difference() {
            cylinder(d = buzzer_recess_d + 3, h = buzzer_recess_depth, $fn = 32);
            translate([0, 0, -1]) cylinder(d = buzzer_recess_d, h = buzzer_recess_depth + 2, $fn = 32);
        }
    // Mounting posts
    mount_post(ad8232_post_a, post_h_front);
    mount_post(ad8232_post_b, post_h_front);
    mount_post(esp32_post_a, post_h_front);
    mount_post(esp32_post_b, post_h_front);
    // Corner screw bosses (thru-holes already cut above; these are just clearance,
    // so no extra boss needed here — front shell uses simple clearance holes only)
}

// ---------------- BACK SHELL ----------------
module case_back() {
    difference() {
        rounded_rect(len_x, len_y, corner_r, h_back);
        translate([wall, wall, skin])
            rounded_rect(len_x - 2*wall, len_y - 2*wall, max(corner_r - wall, 1), h_back);
        // Power switch cutout (through the back face)
        translate([switch_center[0] - switch_size[0]/2, switch_center[1] - switch_size[1]/2, -1])
            cube([switch_size[0], switch_size[1], h_back + 2]);
        // USB-C cutout, bottom edge wall
        translate([usbc_center_x - usbc_w/2, -1, wall + 2])
            cube([usbc_w, wall + 2, usbc_h]);
    }
    // Battery pocket (raised lip / tray, recessed from the inside floor)
    translate([battery_pos[0], battery_pos[1], skin])
        difference() {
            cube([battery_size[0], battery_size[1], battery_depth]);
            translate([wall, wall, -1])
                cube([battery_size[0] - 2*wall, battery_size[1] - 2*wall, battery_depth + 2]);
        }
    // TP4056 mounting posts
    mount_post(tp4056_post_a, post_h_back);
    mount_post(tp4056_post_b, post_h_back);
    // Corner screw bosses (these RECEIVE the screws — self-tapping into boss_id pilot)
    screw_bosses(h_back - 1, through_hole = true);
}

// ---------------- Preview layout ----------------
case_back();
translate([0, len_y + 15, 0]) case_front();

// To export individually, comment the two lines above and uncomment ONE:
// case_back();
// case_front();
