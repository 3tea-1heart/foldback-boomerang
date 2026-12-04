// The extractor and submitted player share these strictly observable features.
inline std::array<float,52> motionContext(const dart::Obs& o, const FeatureRow& base) {
    std::array<float,52> out{};
    std::copy(base.begin(),base.end(),out.begin());
    const auto v = relativeView(o);
    const auto& foe = o.p[1-o.seat];
    const auto& ownDart = o.my_dart();
    const auto& theirDart = o.d[1-o.seat];
    int i = int(base.size());
    auto scalar = [&](double x) {out[i++] = float(std::clamp(x,-4.,4.));};
    auto vector = [&](double x,double y,double scale) {
        scalar(v.along(x,y)/scale);
        scalar(v.across(x,y)/scale);
    };
    vector(ownDart.x-foe.x,ownDart.y-foe.y,4000);
    vector(ownDart.vx,ownDart.vy,750);
    vector(theirDart.vx,theirDart.vy,750);
    for (int state : {dart::D_OUT,dart::D_BACK,dart::D_GROUND,dart::D_CALL}) {
        scalar(ownDart.st==state);
        scalar(theirDart.st==state);
    }
    scalar(foe.st==dart::S_RECALL);
    scalar(foe.st==dart::S_THROW);
    scalar(foe.st==dart::S_SLASH || foe.st==dart::S_KICK);
    scalar(o.me().st==dart::S_DASH);
    scalar(o.me().st==dart::S_STUN);
    scalar(o.me().timer/8.);
    scalar(foe.expose/12.);
    scalar(o.me().expose/12.);
    return out;
}
