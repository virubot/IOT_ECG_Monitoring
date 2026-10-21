// ================================================================
// Compact IoT ECG Monitor — 3D Printable Enclosure v3 (Parametric)
// Component sizes below are taken from real datasheets/listings:
//   AD8232 module        28 x 36 mm   (rotated to 36 x 28 here)
//   ESP32-S3 Super Mini   22.5 x 18 mm (no mounting holes -> tray+tape)
//   TP4056 charger        26 x 17 mm  (2.5mm mounting holes)
//   1.3" OLED (SH1106)    35.4 x 33.5 mm PCB (M3 holes -> recess+lip)
//   2000mAh LiPo LP654060 60 x 40 x 6.5 mm
// Front shell = display + controls + logic. Back shell = battery + charging.
// Joined with 4 corner M2.5 screws. Units: mm.
// ================================================================

// ---- Global case dimensions ----
len_x   = 70;
len_y   = 100;
h_front = 15;
h_back  = 15;
wall     = 2;
corner_r = 6;
skin     = 1.5;

// ---- Corner screw bosses (M2.5 self-tap) ----
boss_od    = 7;
boss_id    = 2.1;
boss_inset = 9;

// ---- Small PCB mounting posts (M2 self-tap) ----
post_od = 5;
post_id = 1.8;
post_h_front = h_front - skin - 1;
post_h_back  = h_back - skin - 1;

// ================= FRONT SHELL layout =====
// OLED 1.3" SH1106, PCB 35.4 x 33.5mm
oled_center = [35, 81];
oled_win    = [30, 15];   // visible active-display cutout
oled_pocket = [37, 35];   // recess sized to the real PCB + clearance
oled_pocket_d = 2;

// AD8232, rotated so its 36mm side runs along the case width
ad8232_center = [20, 47];
ad8232_size   = [36, 28];
ad8232_post_a = [6, 37];
ad8232_post_b = [34, 57];

// ESP32-S3 Super Mini — no mounting holes on real boards, use a tray
esp32_center = [54, 47];
esp32_pocket = [25, 20];
esp32_pocket_d = 1.5;

// Buzzer + status LEDs
buzzer_center = [35, 23];
buzzer_recess_d = 14;
buzzer_recess_depth = 1.5;
led_green = [20, 23];
led_red   = [50, 23];
led_d     = 5.2;

// Start/Stop button
button_center = [35, 9];
button_d      = 12.2;

// Electrode cable exit, left wall (aligned with AD8232 height)
electrode_slot_y = 47;
electrode_slot_w = 8;
electrode_slot_h = 4;

// ================= BACK SHELL layout =====
// 2000mAh LiPo LP654060: 60 x 40 x 6.5mm, mounted vertically
battery_pos   = [2, 20];
battery_size  = [42, 62];
battery_depth = 7.5;

// TP4056, 26 x 17mm, rotated so its 17mm side sits in the side column
tp4056_center = [55, 50];
tp4056_size   = [17, 26];
tp4056_post_a = [49, 40];
tp4056_post_b = [61, 60];

// Slide power switch — through-cut in the BACK face
switch_center = [55, 12];
switch_size   = [10, 4];

// USB-C charging port — bottom edge wall
usbc_center_x = 55;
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
        [boss_inset, boss_inset], [len_x - boss_inset, boss_inset],
        [boss_inset, len_y - boss_inset], [len_x - boss_inset, len_y - boss_inset]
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

module tray(center, size, depth, z0) {
    translate([center[0] - size[0]/2, center[1] - size[1]/2, z0])
    difference() {
        cube([size[0], size[1], depth]);
        translate([wall, wall, -1]) cube([size[0] - 2*wall, size[1] - 2*wall, depth + 2]);
    }
}

// ---------------- FRONT SHELL (printable) ----------------
module case_front() {
    difference() {
        rounded_rect(len_x, len_y, corner_r, h_front);
        translate([wall, wall, skin])
            rounded_rect(len_x - 2*wall, len_y - 2*wall, max(corner_r - wall, 1), h_front);
        translate([oled_center[0] - oled_win[0]/2, oled_center[1] - oled_win[1]/2, -1])
            cube([oled_win[0], oled_win[1], h_front + 2]);
        translate([led_green[0], led_green[1], -1]) cylinder(d = led_d, h = h_front + 2, $fn = 24);
        translate([led_red[0], led_red[1], -1]) cylinder(d = led_d, h = h_front + 2, $fn = 24);
        translate([button_center[0], button_center[1], -1]) cylinder(d = button_d, h = h_front + 2, $fn = 32);
        for (a = [0, 120, 240])
            translate([buzzer_center[0] + 4*cos(a), buzzer_center[1] + 4*sin(a), -1])
                cylinder(d = 1.5, h = h_front + 2, $fn = 12);
        translate([-1, electrode_slot_y - electrode_slot_w/2, h_front/2 - electrode_slot_h/2])
            cube([wall + 2, electrode_slot_w, electrode_slot_h]);
        positions = [
            [boss_inset, boss_inset], [len_x - boss_inset, boss_inset],
            [boss_inset, len_y - boss_inset], [len_x - boss_inset, len_y - boss_inset]
        ];
        for (p = positions)
            translate([p[0], p[1], -1]) cylinder(d = 3, h = h_front + 2, $fn = 24);
    }
    tray(oled_center, oled_pocket, oled_pocket_d, skin);
    tray(esp32_center, esp32_pocket, esp32_pocket_d, skin);
    translate([buzzer_center[0], buzzer_center[1], skin])
        difference() {
            cylinder(d = buzzer_recess_d + 3, h = buzzer_recess_depth, $fn = 32);
            translate([0, 0, -1]) cylinder(d = buzzer_recess_d, h = buzzer_recess_depth + 2, $fn = 32);
        }
    mount_post(ad8232_post_a, post_h_front);
    mount_post(ad8232_post_b, post_h_front);
}

// ---------------- BACK SHELL (printable) ----------------
module case_back() {
    difference() {
        rounded_rect(len_x, len_y, corner_r, h_back);
        translate([wall, wall, skin])
            rounded_rect(len_x - 2*wall, len_y - 2*wall, max(corner_r - wall, 1), h_back);
        translate([switch_center[0] - switch_size[0]/2, switch_center[1] - switch_size[1]/2, -1])
            cube([switch_size[0], switch_size[1], h_back + 2]);
        translate([usbc_center_x - usbc_w/2, -1, wall + 2])
            cube([usbc_w, wall + 2, usbc_h]);
    }
    tray(battery_pos + [battery_size[0]/2, battery_size[1]/2], battery_size, battery_depth, skin);
    mount_post(tp4056_post_a, post_h_back);
    mount_post(tp4056_post_b, post_h_back);
    screw_bosses(h_back - 1, through_hole = true);
}

// ---------------- Component placeholders (visualization ONLY, not printed) ----------------
module label(txt, pos, z, size=4.2, col="black") {
    color(col) translate([pos[0], pos[1], z])
        linear_extrude(0.6) text(txt, size=size, halign="center", valign="bottom", font="Liberation Sans:style=Bold");
}

module viz_components() {
    // AD8232
    color("firebrick") translate([ad8232_center[0]-ad8232_size[0]/2, ad8232_center[1]-ad8232_size[1]/2, skin])
        cube([ad8232_size[0], ad8232_size[1], 5]);
    label("AD8232", [ad8232_center[0], ad8232_center[1]-2], skin+5.1);

    // ESP32-S3 -- bright, unmistakable color + USB-C nub + label
    color("RoyalBlue") translate([esp32_center[0]-esp32_pocket[0]/2+1, esp32_center[1]-esp32_pocket[1]/2+1, skin])
        cube([esp32_pocket[0]-2, esp32_pocket[1]-2, 5]);
    color("silver") translate([esp32_center[0]-4, esp32_center[1]+esp32_pocket[1]/2-2, skin+5])
        cube([8, 3, 2]); // USB-C connector nub
    label("ESP32-S3", [esp32_center[0], esp32_center[1]-3], skin+7.1, col="black");

    // OLED (board + dark screen face)
    color("gray") translate([oled_center[0]-oled_pocket[0]/2, oled_center[1]-oled_pocket[1]/2, skin])
        cube([oled_pocket[0], oled_pocket[1], 4]);
    color("black") translate([oled_center[0]-oled_win[0]/2, oled_center[1]-oled_win[1]/2, skin+3.9])
        cube([oled_win[0], oled_win[1], 1]);
    label("OLED 1.3\"", [oled_center[0], oled_center[1]+oled_pocket[1]/2+1], skin+5, col="black");

    // Buzzer
    color("black") translate([buzzer_center[0], buzzer_center[1], skin+1.5]) cylinder(d=12, h=8, $fn=32);
    label("BUZZER", [buzzer_center[0], buzzer_center[1]-9.5], skin, size=3.4);

    // LEDs
    color("green") translate([led_green[0], led_green[1], skin]) cylinder(d=5, h=5, $fn=16);
    label("PWR", [led_green[0], led_green[1]-8], skin, size=3.2);
    color("red") translate([led_red[0], led_red[1], skin]) cylinder(d=5, h=5, $fn=16);
    label("ALERT", [led_red[0], led_red[1]-8], skin, size=3.2);

    // Button
    color("dimgray") translate([button_center[0], button_center[1], skin]) cylinder(d=12, h=6, $fn=24);
    label("START/STOP", [button_center[0], button_center[1]-9], skin, size=3.2);
}

module viz_back_components() {
    // Battery pack
    color("goldenrod") translate([battery_pos[0]+1, battery_pos[1]+1, skin])
        cube([battery_size[0]-2, battery_size[1]-2, 6.5]);
    label("LiPo 2000mAh", [battery_pos[0]+battery_size[0]/2, battery_pos[1]+battery_size[1]/2], skin+6.7, size=3.6);

    // TP4056
    color("DodgerBlue") translate([tp4056_center[0]-tp4056_size[0]/2, tp4056_center[1]-tp4056_size[1]/2, skin])
        cube([tp4056_size[0], tp4056_size[1], 3]);
    label("TP4056", [tp4056_center[0], tp4056_center[1]+tp4056_size[1]/2+2], skin+3.1, size=3.2);

    // Switch
    color("black") translate([switch_center[0]-5, switch_center[1]-2, skin]) cube([10,4,4]);
    label("SWITCH", [switch_center[0], switch_center[1]-9], skin, size=3.2);
}

// ---------------- Preview: shells side by side for printing ----------------
case_back();
translate([0, len_y + 15, 0]) case_front();

// To export individually, comment the two lines above and uncomment ONE:
// case_back();
// case_front();
