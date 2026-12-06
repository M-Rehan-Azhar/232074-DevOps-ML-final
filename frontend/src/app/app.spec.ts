import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { App } from './app';
import { FEATURES } from './feature-schema';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
  });

  it('creates the app with the 17-input schema', () => {
    const fixture = TestBed.createComponent(App);
    expect(fixture.componentInstance).toBeTruthy();
    expect(FEATURES.length).toBe(17);
  });

  it('renders the title and one control per feature', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('h1')?.textContent).toContain('Social Media Virality');
    expect(el.querySelectorAll('.field').length).toBe(FEATURES.length);
  });

  it('builds a payload only when every field is filled', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.loadSample();
    app.values['topic'] = null;
    app.predict();
    expect(app.error()).toContain('Topic');
  });
});
