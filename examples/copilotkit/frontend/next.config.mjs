/** @type {import('next').NextConfig} */
const nextConfig = {
  webpack: (config, { webpack }) => {
    // Newer CopilotKit versions import maplibre-gl, an optional package for map widgets, and the
    // build fails without it. This app shows no maps. Remove this if yours does.
    config.plugins.push(new webpack.IgnorePlugin({ resourceRegExp: /^maplibre-gl$/ }));
    return config;
  },
};

export default nextConfig;
