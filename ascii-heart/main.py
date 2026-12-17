# Growing ASCII Heart
# Creative Coding with Python
# Concepts: pygame, math, animation timing, easing
# Builds a heart from glowing characters, then makes it pulse.

import math
import random
import pygame

WIDTH, HEIGHT = 720, 960
FPS = 30
BUILD_SECONDS = 5.0
BACKGROUND = (8, 9, 17)
CHARS = ".+*♡"

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("pythonwsumy | Growing ASCII Heart")
clock = pygame.time.Clock()
font = pygame.font.SysFont("consolas", 17, bold=True)
small_font = pygame.font.SysFont("consolas", 16)

random.seed(20)
points = []
for row in range(-21, 22):
    for col in range(-25, 26):
        x = col / 15.0
        y = -row / 15.0
        shape = (x*x + y*y - 1)**3 - x*x*y*y*y
        if shape <= 0:
            points.append((col, row, random.random(), random.choice(CHARS)))

# Reveal the heart from the bottom upwards, with a little randomness.
points.sort(key=lambda p: (-p[1] + (p[2] - 0.5) * 5))
start_time = pygame.time.get_ticks()
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

    elapsed = (pygame.time.get_ticks() - start_time) / 1000.0
    progress = min(1.0, elapsed / BUILD_SECONDS)
    # Smooth reveal: slow start, faster middle, slow finish.
    eased = progress * progress * (3 - 2 * progress)
    visible_count = int(len(points) * eased)

    screen.fill(BACKGROUND)
    pulse_time = max(0.0, elapsed - BUILD_SECONDS)
    phase = pulse_time % 1.4
    beat = math.exp(-((phase - 0.18) / 0.11)**2)
    beat += 0.65 * math.exp(-((phase - 0.42) / 0.14)**2)
    scale = 1.0 + (0.10 * beat if progress >= 1.0 else 0.0)

    center_x = WIDTH // 2
    center_y = HEIGHT // 2 - 30
    for col, row, seed, char in points[:visible_count]:
        x = center_x + col * 12 * scale
        y = center_y + row * 12 * scale
        shimmer = (math.sin(elapsed * 2.5 + seed * 12) + 1) / 2
        brightness = 0.62 + 0.38 * shimmer
        color = (
            min(255, int((215 + 40 * beat) * brightness)),
            min(255, int((58 + 65 * seed) * brightness)),
            min(255, int((115 + 90 * seed) * brightness)),
        )
        glyph = font.render(char, True, color)
        screen.blit(glyph, (int(x), int(y)))

    title = small_font.render("pythonwsumy  /  creative coding", True, (115, 120, 145))
    screen.blit(title, (30, 35))
    status = "forming..." if progress < 1.0 else "beating"
    footer = small_font.render(f"heart.py   |   {status}   |   {FPS} fps", True, (105, 110, 130))
    screen.blit(footer, (30, HEIGHT - 48))

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()
