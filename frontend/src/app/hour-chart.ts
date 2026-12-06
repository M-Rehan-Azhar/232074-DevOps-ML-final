import { Component, computed, input, signal } from '@angular/core';
import { Observed } from './prediction.service';

/**
 * Observed breakout rate by posting hour (training data) with its 95% Wilson
 * confidence band, plus a dashed reference line at the overall rate.
 */
@Component({
  selector: 'app-hour-chart',
  template: `
    <div class="wrap">
      <svg viewBox="0 0 520 200" role="img" aria-label="Observed breakout rate by posting hour with 95% confidence band"
           (mouseleave)="hover.set(null)">
        @for (t of yTicks(); track t.v) {
          <line x1="44" x2="500" [attr.y1]="t.y" [attr.y2]="t.y" class="grid" />
          <text x="38" [attr.y]="t.y + 4" class="axis end">{{ t.label }}</text>
        }
        @for (h of xTicks; track h) {
          <text [attr.x]="x(h)" y="192" class="axis mid">{{ h }}:00</text>
        }
        <path [attr.d]="band()" class="band" />
        <line x1="44" x2="500" [attr.y1]="y(overall())" [attr.y2]="y(overall())" class="ref" />
        <text x="500" [attr.y]="y(overall()) - 5" class="axis end">overall {{ (overall() * 100).toFixed(1) }}%</text>
        <path [attr.d]="line()" class="line" />
        @if (current(); as c) {
          <line [attr.x1]="x(c)" [attr.x2]="x(c)" y1="12" y2="170" class="now" />
          <text [attr.x]="x(c) + 4" y="20" class="axis">your hour</text>
        }
        @if (hover(); as h) {
          <line [attr.x1]="x(+h.option)" [attr.x2]="x(+h.option)" y1="12" y2="170" class="cross" />
          <circle [attr.cx]="x(+h.option)" [attr.cy]="y(h.rate)" r="4.5" class="dot" />
        }
        @for (p of data(); track p.option) {
          <rect [attr.x]="x(+p.option) - 10" y="8" width="20" height="164" class="hit" (mouseenter)="hover.set(p)" />
        }
      </svg>
      @if (hover(); as h) {
        <div class="tip" [style.left.%]="(x(+h.option) / 520) * 100">
          <b>{{ h.option }}:00</b> {{ (h.rate * 100).toFixed(1) }}%
          <span>95% CI {{ (h.ci_low * 100).toFixed(1) }}–{{ (h.ci_high * 100).toFixed(1) }}% · n={{ h.n }}{{ h.n < 100 ? ' (sparse)' : '' }}</span>
        </div>
      }
    </div>
  `,
  styles: `
    .wrap { position: relative; }
    svg { width: 100%; height: auto; display: block; }
    .grid { stroke: var(--line); }
    .axis { font: 500 10px var(--font); fill: var(--muted); }
    .end { text-anchor: end; } .mid { text-anchor: middle; }
    .band { fill: var(--accent-soft); fill-opacity: .35; }
    .line { fill: none; stroke: var(--accent); stroke-width: 2; stroke-linejoin: round; }
    .ref { stroke: var(--ink); stroke-opacity: .35; stroke-dasharray: 4 4; }
    .now { stroke: var(--muted); stroke-dasharray: 3 3; }
    .cross { stroke: var(--ink); stroke-opacity: .25; }
    .dot { fill: var(--surface); stroke: var(--accent); stroke-width: 2; }
    .hit { fill: transparent; cursor: crosshair; }
    .tip { position: absolute; top: -8px; transform: translateX(-50%); background: var(--ink); color: #fff;
           font-size: 12px; padding: 5px 9px; border-radius: 6px; pointer-events: none; white-space: nowrap; }
    .tip span { display: block; opacity: .75; font-size: 11px; }
  `,
})
export class HourChart {
  readonly data = input.required<Observed[]>();
  readonly current = input<number | null>(null);
  readonly hover = signal<Observed | null>(null);
  readonly xTicks = [1, 6, 12, 18, 23];

  readonly overall = computed(() => {
    const d = this.data();
    const n = d.reduce((a, o) => a + o.n, 0);
    return n ? d.reduce((a, o) => a + o.rate * o.n, 0) / n : 0;
  });

  private readonly range = computed(() => {
    // Scale to hours with at least 500 posts so a few sparse night hours
    // (n < 100, very wide intervals) don't flatten the chart; they are clipped.
    const d = this.data().filter(o => o.n >= 500);
    const lo = Math.max(0, Math.min(...d.map(o => o.ci_low)) - 0.01);
    const hi = Math.min(1, Math.max(...d.map(o => o.ci_high)) + 0.01);
    return { lo, hi };
  });

  x(h: number) { return 44 + ((h - 1) / 22) * 456; }
  y(p: number) {
    const { lo, hi } = this.range();
    const v = Math.min(hi, Math.max(lo, p));
    return 170 - ((v - lo) / (hi - lo)) * 156;
  }

  readonly line = computed(() =>
    this.data().map((d, i) => `${i ? 'L' : 'M'}${this.x(+d.option).toFixed(1)},${this.y(d.rate).toFixed(1)}`).join(''));

  readonly band = computed(() => {
    const d = this.data();
    const top = d.map((o, i) => `${i ? 'L' : 'M'}${this.x(+o.option).toFixed(1)},${this.y(o.ci_high).toFixed(1)}`).join('');
    const bottom = [...d].reverse().map(o => `L${this.x(+o.option).toFixed(1)},${this.y(o.ci_low).toFixed(1)}`).join('');
    return `${top}${bottom}Z`;
  });

  readonly yTicks = computed(() => {
    const { lo, hi } = this.range();
    return [0, 0.5, 1].map(f => {
      const v = lo + f * (hi - lo);
      return { v, y: this.y(v), label: `${(v * 100).toFixed(0)}%` };
    });
  });
}
