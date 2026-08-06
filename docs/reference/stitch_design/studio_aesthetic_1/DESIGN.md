---
name: Studio Aesthetic
colors:
  surface: '#0b1326'
  surface-dim: '#0b1326'
  surface-bright: '#31394d'
  surface-container-lowest: '#060e20'
  surface-container-low: '#131b2e'
  surface-container: '#171f33'
  surface-container-high: '#222a3d'
  surface-container-highest: '#2d3449'
  on-surface: '#dae2fd'
  on-surface-variant: '#c7c4d7'
  inverse-surface: '#dae2fd'
  inverse-on-surface: '#283044'
  outline: '#908fa0'
  outline-variant: '#464554'
  surface-tint: '#c0c1ff'
  primary: '#c0c1ff'
  on-primary: '#1000a9'
  primary-container: '#8083ff'
  on-primary-container: '#0d0096'
  inverse-primary: '#494bd6'
  secondary: '#b9c8de'
  on-secondary: '#233143'
  secondary-container: '#39485a'
  on-secondary-container: '#a7b6cc'
  tertiary: '#bcc7de'
  on-tertiary: '#263143'
  tertiary-container: '#8691a7'
  on-tertiary-container: '#1f2a3c'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#e1e0ff'
  primary-fixed-dim: '#c0c1ff'
  on-primary-fixed: '#07006c'
  on-primary-fixed-variant: '#2f2ebe'
  secondary-fixed: '#d4e4fa'
  secondary-fixed-dim: '#b9c8de'
  on-secondary-fixed: '#0d1c2d'
  on-secondary-fixed-variant: '#39485a'
  tertiary-fixed: '#d8e3fb'
  tertiary-fixed-dim: '#bcc7de'
  on-tertiary-fixed: '#111c2d'
  on-tertiary-fixed-variant: '#3c475a'
  background: '#0b1326'
  on-background: '#dae2fd'
  surface-variant: '#2d3449'
typography:
  display-lg:
    fontFamily: Manrope
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Manrope
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Manrope
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  body-lg:
    fontFamily: Manrope
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-md:
    fontFamily: Manrope
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  label-sm:
    fontFamily: Geist
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.05em
  headline-lg-mobile:
    fontFamily: Manrope
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  unit: 8px
  container-padding: 32px
  gutter: 24px
  stack-gap: 16px
---

## Brand & Style

This design system shifts from a rigid, tactical interface to a refined, spacious environment tailored for creative professionals. The brand personality is sophisticated, calm, and unobtrusive, acting as a quiet stage for the user’s content. 

The aesthetic is rooted in **Minimalism** with a heavy influence of **Glassmorphism**. It prioritizes negative space and high-quality typography to reduce cognitive load. Visual interest is generated through soft light play, depth, and subtle background blurs rather than aggressive structural lines. The emotional response should be one of focused serenity—moving away from the "urgency" of a command center toward the "flow" of a premium studio.

## Colors

The palette is anchored by a deep navy and indigo foundation, providing a cinematic backdrop. 

- **Primary:** A refined Indigo (#6366F1) used sparingly for calls to action and active states.
- **Secondary:** A soft Slate Gray (#94A3B8) used for secondary text and icons to ensure a low-contrast, harmonious feel.
- **Surface Colors:** Deep Navy (#0F172A) serves as the base layer, while (#1E293B) is used for elevated containers.
- **Accents:** Instead of harsh neons, use low-opacity glows and soft "light leaks" using the primary color at 10-15% opacity to indicate focus or activity.

## Typography

The system utilizes **Manrope** for the vast majority of the interface to provide a modern, balanced, and highly legible experience. Its wide apertures and geometric shapes feel premium and approachable.

**Geist** is reserved exclusively for small data labels, metadata, and technical readouts, providing a precise, technical edge without overwhelming the "Studio" aesthetic. 

Keep line heights generous to maintain the spacious feel. Large headlines should use tighter letter spacing to feel more cohesive, while small labels should be slightly tracked out for clarity.

## Layout & Spacing

This design system uses a **Fluid Grid** model with generous safe areas to prevent the UI from feeling cramped. 

- **Desktop:** 12-column grid with 24px gutters and 40px side margins. Content is often centered with significant whitespace on the flanks to draw focus.
- **Tablet:** 8-column grid with 20px gutters and 32px margins.
- **Mobile:** 4-column grid with 16px gutters and 20px margins.

Spacing follows an 8px rhythmic scale. Components should prioritize internal padding over external margins to create "islands" of content that feel substantial and tactile. Use vertical stacks with consistent 16px or 24px gaps to maintain a clear visual hierarchy.

## Elevation & Depth

Depth is achieved through **Glassmorphism** and **Tonal Layering** rather than traditional drop shadows.

- **Base Layer:** The darkest navy shade, completely opaque.
- **Floating Containers:** Use a semi-transparent fill (primary color or neutral at 40-60% opacity) with a `24px` backdrop blur. 
- **Edges:** Instead of borders, use a "Rim Light" effect—a 1px inner stroke with a gradient from top-left (white at 15% opacity) to bottom-right (transparent). This mimics the way light hits a physical glass edge.
- **Shadows:** Use only one level of shadow for the highest-priority modals: a very wide, ultra-soft indigo-tinted glow (`0px 20px 40px rgba(99, 102, 241, 0.1)`).

## Shapes

The shape language is defined by soft, continuous curves. A standard radius of `12px` (roundedness level 2) is applied to all primary UI elements including buttons, input fields, and small cards. 

Large layout containers and parent sections should scale up to `24px` (roundedness level 3) to create a "nested" aesthetic where outer corners are softer than inner ones. This approach removes the aggression of sharp corners, reinforcing the professional, tool-like nature of the interface.

## Components

- **Buttons:** Primary buttons use a solid indigo fill with white text. Secondary buttons use the glass effect (blur + rim light) with no background color. All buttons feature `12px` rounded corners and a minimum height of `44px` for a premium, tactile feel.
- **Input Fields:** Subdued backgrounds (#1E293B) with a subtle `1px` border that brightens to the primary indigo only when focused.
- **Chips:** Small, pill-shaped elements with low-contrast backgrounds. Use the `label-sm` typography.
- **Cards:** Use the glassmorphism treatment. Cards should not have heavy shadows; their separation from the background is defined by their slightly lighter tonal value and backdrop blur.
- **Lists:** Clean rows with `1px` subtle dividers (10% white). Hover states should be indicated by a soft, rounded background highlight rather than an outline.
- **Glass Overlays:** Modals and dropdowns should maximize the backdrop-filter: blur(20px) property to maintain context of the underlying UI while providing clear focus.