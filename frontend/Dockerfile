# ---- Stage 1: build the Angular app -----------------------------------------
# Angular CLI 22 supports Node ^22.22.3 || ^24.15.0, so the LTS line 24 is used
# (node:26 from the lab handout is rejected by the CLI's engine check).
FROM node:24-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npx ng build --configuration production

# ---- Stage 2: serve the static files with nginx ------------------------------
FROM nginx:1.29-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist/frontend/browser /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1
