# Add inside `namespace :admin do` in config/routes.rb:

resources :tokens, only: [:index], param: :token do
  member do
    post :invalidate
  end
  collection do
    post :bulk_invalidate
  end
end

# Resulting paths:
# GET    /admin/tokens
# POST   /admin/tokens/:token/invalidate
# POST   /admin/tokens/bulk_invalidate
